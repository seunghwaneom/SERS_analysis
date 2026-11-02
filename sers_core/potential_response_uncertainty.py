"""Uncertainty, profile, sensitivity, and injection-recovery diagnostics.

The bootstrap ledger is deliberately explicit about failed, bound, multimodal,
and noise-failed replicates.  A missing replicate is never silently converted
into a zero uncertainty or an upper confidence limit.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256
import itertools
import struct
from typing import Any, Callable, Final, Mapping, Sequence

import numpy as np

from .models import observed_pseudo_voigt_unit_area
from .potential_response_observables import derive_model_observables
from .potential_response_types import canonical_role


def _safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _native_runs(native_indices: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return inclusive positional runs with consecutive native acquisition labels."""
    native = np.asarray(native_indices, dtype=int).reshape(-1)
    if native.size == 0:
        return ()
    breaks = np.flatnonzero(np.abs(np.diff(native)) != 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, native.size - 1]
    return tuple((int(start), int(end)) for start, end in zip(starts, ends))


def _valid_block_starts(native_indices: np.ndarray, block_size: int) -> np.ndarray:
    native = np.asarray(native_indices, dtype=int).reshape(-1)
    if native.size == 0:
        return np.empty(0, dtype=int)
    width = max(1, min(int(block_size), native.size))
    starts: list[int] = []
    for run_start, run_end in _native_runs(native):
        run_length = run_end - run_start + 1
        if run_length < width:
            starts.append(run_start)
        else:
            starts.extend(range(run_start, run_end - width + 2))
    return np.asarray(starts, dtype=int)


def _block_start_pattern(
    native_indices: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
    n_blocks: int | None = None,
) -> np.ndarray:
    """Draw enough starts to cover the native grid without bridging its gaps."""
    native = np.asarray(native_indices, dtype=int).reshape(-1)
    starts = _valid_block_starts(native, block_size)
    if starts.size == 0:
        return np.empty(0, dtype=int)
    if n_blocks is not None:
        return starts[rng.integers(0, starts.size, size=int(n_blocks))]

    run_ends = np.empty(native.size, dtype=int)
    for begin, end in _native_runs(native):
        run_ends[begin : end + 1] = end
    width = max(1, int(block_size))
    pattern: list[int] = []
    covered = 0
    while covered < native.size:
        start = int(starts[rng.integers(0, starts.size)])
        pattern.append(start)
        covered += min(width, int(run_ends[start]) - start + 1)
    return np.asarray(pattern, dtype=int)


def moving_block_indices(
    n: int,
    block_size: int,
    rng: np.random.Generator,
    pattern: np.ndarray | None = None,
    *,
    native_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Draw non-wrapping contiguous native blocks with an explicit gap policy.

    Blocks never use modulo alignment or bridge a gap in ``native_indices``.
    The returned positions are always sampled in observed array order; short
    native runs are sampled as compact runs.  A supplied pattern consists of
    valid positional block starts and is safe to share only for identical
    native grids.
    """
    if n < 1:
        return np.empty(0, dtype=int)
    if block_size < 1:
        raise ValueError("block_size must be positive")
    native = (
        np.arange(n, dtype=int)
        if native_indices is None
        else np.asarray(native_indices, dtype=int).reshape(-1)
    )
    if native.size != n:
        raise ValueError("native_indices must match residual length")
    valid = _valid_block_starts(native, block_size)
    if valid.size == 0:
        return np.arange(n, dtype=int)
    starts = (
        np.asarray(pattern, dtype=int).reshape(-1)
        if pattern is not None
        else _block_start_pattern(native, block_size, rng)
    )
    valid_set = set(int(value) for value in valid)
    if starts.size == 0 or any(int(value) not in valid_set for value in starts):
        if pattern is not None:
            raise ValueError(
                "shared block pattern is incompatible with this native grid"
            )
        starts = _block_start_pattern(native, block_size, rng)
    runs = _native_runs(native)
    indices: list[int] = []
    for start_value in starts:
        start = int(start_value)
        run_end = next((end for begin, end in runs if begin <= start <= end), start)
        width = min(int(block_size), run_end - start + 1)
        indices.extend(range(start, start + width))
        if len(indices) >= n:
            break
    if len(indices) < n:
        if pattern is not None:
            raise ValueError(
                "shared block pattern does not contain enough gap-respecting blocks"
            )
        fill = _block_start_pattern(native, block_size, rng, n_blocks=max(1, n))
        for start_value in fill:
            start = int(start_value)
            run_end = next((end for begin, end in runs if begin <= start <= end), start)
            indices.extend(
                range(start, start + min(int(block_size), run_end - start + 1))
            )
            if len(indices) >= n:
                break
    return np.asarray(indices[:n], dtype=int)


def _resample_residual(
    residual: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
    pattern: np.ndarray | None = None,
    *,
    native_indices: np.ndarray | None = None,
) -> np.ndarray:
    values = np.asarray(residual, dtype=float).reshape(-1)
    if values.size == 0:
        return values.copy()
    positions = moving_block_indices(
        values.size,
        block_size,
        rng,
        pattern,
        native_indices=native_indices,
    )
    return values[positions]


# Group ids carry absolute paths and record ids carry file names, so the order
# in which groups and records reach the resampler is not lab metadata.  Every
# draw therefore comes from its own stream keyed by the arrays it perturbs.
BOOTSTRAP_SEED_DERIVATION: Final = "content_keyed_replicate_group_record/v1"


def _seed_frame(tag: str, payload: bytes) -> bytes:
    encoded = tag.encode("ascii")
    return (
        struct.pack("<H", len(encoded))
        + encoded
        + struct.pack("<Q", len(payload))
        + payload
    )


def _non_negative_seed(seed: Any) -> int:
    value = int(seed)
    if value < 0:
        raise ValueError("seed must be a non-negative integer")
    return value


def _record_content_key(
    voltage: Any,
    x: Any,
    observed: Any,
    native_indices: Any,
) -> bytes:
    """Digest one record's lab voltage and its measured input spectrum.

    Fitted and residual arrays are left out: the joint fit's last digits move
    with record order and with the machine, and keying on them would
    re-randomize every draw in the group whenever those digits moved.
    """
    try:
        voltage_bytes = struct.pack("<d", float(voltage))
    except (TypeError, ValueError):
        voltage_bytes = b""
    digest = sha256(b"sers-potential-bootstrap-record/v1\0")
    digest.update(_seed_frame("voltage", voltage_bytes))
    for tag, values, dtype in (
        ("x", x, "<f8"),
        ("observed", observed, "<f8"),
        ("native-indices", native_indices, "<i8"),
    ):
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype).reshape(-1))
        digest.update(_seed_frame(tag, array.tobytes(order="C")))
    return digest.digest()


def _group_content_key(model_id: str, record_keys: Sequence[bytes]) -> bytes:
    """Digest the selected model and its records as an unordered set."""
    digest = sha256(b"sers-potential-bootstrap-group/v1\0")
    digest.update(_seed_frame("model-id", str(model_id).encode("utf-8")))
    for key in sorted(record_keys):
        digest.update(_seed_frame("record", key))
    return digest.digest()


def _key_occurrences(keys: Sequence[bytes]) -> tuple[int, ...]:
    """Number equal keys in input order.

    Only byte-identical content shares a key, so the occurrence index keeps
    duplicates on independent streams; which duplicate gets which stream can
    swap with order, but their inputs are identical.
    """
    seen: dict[bytes, int] = {}
    occurrences: list[int] = []
    for key in keys:
        occurrence = seen.get(key, 0)
        occurrences.append(occurrence)
        seen[key] = occurrence + 1
    return tuple(occurrences)


def _content_stream(
    purpose: str,
    seed: int,
    replicate_index: int,
    group_key: bytes,
    *,
    group_occurrence: int = 0,
    record_key: bytes = b"",
    record_occurrence: int = 0,
    cell: Sequence[float] = (),
) -> np.random.Generator:
    """Return the stream for one purpose, seed, replicate, group and record."""
    seed_bytes = b"sers-potential-bootstrap-seed/v1\0" + _seed_frame(
        "purpose", purpose.encode("ascii")
    )
    for tag, payload in (
        ("seed", str(int(seed)).encode("ascii")),
        ("replicate", str(int(replicate_index)).encode("ascii")),
        ("group", group_key),
        ("group-occurrence", str(int(group_occurrence)).encode("ascii")),
        ("record", record_key),
        ("record-occurrence", str(int(record_occurrence)).encode("ascii")),
        ("cell", ",".join(float(value).hex() for value in cell).encode("ascii")),
    ):
        seed_bytes += _seed_frame(tag, payload)
    return np.random.default_rng(
        int.from_bytes(sha256(seed_bytes).digest()[:8], "little")
    )


def _fit_group_callable() -> Callable[..., Mapping[str, Any]]:
    from .potential_response import fit_group

    return fit_group


def _resolve_model_id(
    models: Mapping[str, Any],
    settings: Any,
    model_id: str | None,
    *,
    operation: str,
) -> str:
    """Resolve one model without silently falling back to the first model."""
    available = tuple(str(key) for key in models)
    if model_id is not None:
        token = str(model_id)
        if token not in models:
            raise ValueError(
                f"{operation}: requested model_id {token!r} is unavailable; "
                f"available={list(available)!r}"
            )
        return token
    if len(available) == 1:
        return available[0]
    raise ValueError(
        f"{operation}: model_id is required when multiple models are available; "
        f"available={list(available)!r}"
    )


def _settings_for_model(settings: Any, model_id: str) -> Any:
    """Restrict each uncertainty refit to the selected model only."""
    models = getattr(settings, "models", None)
    if models is not None and tuple(models) == (model_id,):
        return settings
    try:
        return replace(settings, models=(model_id,))
    except (TypeError, ValueError):
        clone = deepcopy(settings)
        setattr(clone, "models", (model_id,))
        return clone


def _same_native_grid(records: Sequence[Mapping[str, Any]]) -> bool:
    if not records:
        return False
    first_x = np.asarray(records[0].get("x", []), dtype=float)
    first_native = np.asarray(records[0].get("native_indices", []), dtype=int)
    return all(
        np.array_equal(np.asarray(record.get("x", []), dtype=float), first_x)
        and np.array_equal(
            np.asarray(record.get("native_indices", []), dtype=int), first_native
        )
        for record in records[1:]
    )


def _grid_policy(
    records: Sequence[Mapping[str, Any]], requested_shared: bool
) -> dict[str, Any]:
    same = _same_native_grid(records)
    if requested_shared and same:
        return {
            "requested_shared": True,
            "effective_shared": True,
            "status": "shared_pattern_allowed_identical_native_indices_and_x",
            "reason": None,
        }
    if requested_shared and not same:
        return {
            "requested_shared": True,
            "effective_shared": False,
            "status": "independent_patterns_native_grid_mismatch",
            "reason": "shared blocks require identical native_indices and x; no modulo alignment",
        }
    return {
        "requested_shared": False,
        "effective_shared": False,
        "status": "independent_patterns_requested",
        "reason": None,
    }


def _source_group(group: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct a fit-group input from native arrays retained in a model."""
    output = {
        "group_id": group.get("group_id", "bootstrap"),
        "identity": deepcopy(group.get("identity", {})),
        "records": [],
    }
    for record in model.get("records", []):
        item = {
            key: deepcopy(record.get(key))
            for key in (
                "record_id",
                "voltage",
                "x",
                "y",
                "native_indices",
                "metadata",
                "timestamp",
            )
            if key in record
        }
        item.setdefault("metadata", {})
        output["records"].append(item)
    return output


@dataclass(frozen=True)
class _ResampledRecord:
    fitted: np.ndarray
    residual: np.ndarray
    native_indices: np.ndarray
    key: bytes
    occurrence: int


@dataclass(frozen=True)
class _ResampledModel:
    group_key: bytes
    records: tuple[_ResampledRecord, ...]


def _resampled_model(model: Mapping[str, Any], model_id: str) -> _ResampledModel:
    """Validate the arrays a bootstrap perturbs and key them by content."""
    arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    keys: list[bytes] = []
    for model_record in model.get("records", []):
        fitted = np.asarray(model_record.get("fitted", []), dtype=float)
        residual = np.asarray(model_record.get("residual", []), dtype=float)
        native = np.asarray(model_record.get("native_indices", []), dtype=int)
        if fitted.shape != residual.shape or native.shape != residual.shape:
            raise ValueError(
                "bootstrap requires fitted, residual, and native index arrays with equal shape"
            )
        arrays.append((fitted, residual, native))
        keys.append(
            _record_content_key(
                model_record.get("voltage"),
                model_record.get("x", []),
                model_record.get("y", []),
                native,
            )
        )
    return _ResampledModel(
        group_key=_group_content_key(model_id, keys),
        records=tuple(
            _ResampledRecord(fitted, residual, native, key, occurrence)
            for (fitted, residual, native), key, occurrence in zip(
                arrays, keys, _key_occurrences(keys)
            )
        ),
    )


def _perturbed_group(
    group: Mapping[str, Any],
    model: Mapping[str, Any],
    content: _ResampledModel,
    block_size: int,
    *,
    seed: int,
    replicate_index: int,
    group_occurrence: int,
    shared_pattern: np.ndarray | None,
) -> dict[str, Any]:
    output = _source_group(group, model)
    for record, resampled in zip(output["records"], content.records):
        # One stream per record: file-name order cannot move residual blocks
        # between potentials, and group order cannot move them between SPOTs.
        rng = _content_stream(
            "record",
            seed,
            replicate_index,
            content.group_key,
            group_occurrence=group_occurrence,
            record_key=resampled.key,
            record_occurrence=resampled.occurrence,
        )
        native = resampled.native_indices
        residual = resampled.residual
        pattern = shared_pattern
        if pattern is None:
            pattern = _block_start_pattern(native, block_size, rng)
        centered = residual - float(np.mean(residual)) if residual.size else residual
        record["y"] = (
            resampled.fitted
            + _resample_residual(
                centered,
                block_size,
                rng,
                pattern,
                native_indices=native,
            )
        ).tolist()
    return output


def _classify_replicate(model: Mapping[str, Any]) -> tuple[str, list[str]]:
    flags = (
        [str(flag) for flag in model.get("flags", [])]
        if isinstance(model, Mapping)
        else []
    )
    status = (
        str(model.get("status", "failed")) if isinstance(model, Mapping) else "failed"
    )
    lowered = {flag.casefold() for flag in flags}
    noise = model.get("noise", {}) if isinstance(model, Mapping) else {}
    noise_status = (
        str(noise.get("status", "")).casefold() if isinstance(noise, Mapping) else ""
    )
    noise_converged = noise.get("converged") if isinstance(noise, Mapping) else None
    if (
        lowered & {"noise_failure", "noise_not_converged"}
        or noise_status in {"failed", "not_converged"}
        or noise_converged is False
    ):
        return "noise_failed", flags
    if (
        any("bound" in flag or "constraint" in flag for flag in lowered)
        or "bound" in status.casefold()
    ):
        return "bound", flags
    if (
        any(
            "multi" in flag or "basin" in flag or "correspondence_unstable" in flag
            for flag in lowered
        )
        or "multi" in status.casefold()
    ):
        return "multimodal", flags
    if (
        status in {"failed", "fit_failed", "not_attempted"}
        or not model.get("records")
        or model.get("optimizer", {}).get("converged") is False
    ):
        return "fit_failed", flags
    return "ok", flags


_NONSTATISTIC_BRANCHES = frozenset(
    {
        "x",
        "y",
        "curve",
        "native_indices",
        "target_native_indices",
        "target_sample_positions",
        "normalized_cc_envelope",
        "coalitions",
        "summaries",
        "effects",
        "local_maxima",
        "competing_minima",
        "numerical_state",
        "n_expected_known",
        "n_unidentified_rows",
        "unidentified_rows",
        "window_cm1",
        "signal_range_cm1",
        "reference_range_cm1",
        "target_range_cm1",
        "common_native_range_cm1",
        "voltage",
        "u_relative_to_reference",
        "u_relative_to_u0",
        "reference_voltage",
        "u0",
        "n_points",
        "native_points",
        "derived_evaluation_points",
        "additional_fitting_observations",
        "fitted_trajectories",
        "imposed_linear_predictions",
        "imposed_quadratic_predictions",
    }
)


def _flatten_numeric(value: Any, prefix: str = "") -> dict[str, float]:
    """Flatten stable observable identities, never booleans or status flags."""
    values: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in _NONSTATISTIC_BRANCHES or (
                key == "components" and "records" in value
            ):
                continue
            values.update(
                _flatten_numeric(item, f"{prefix}.{key}" if prefix else str(key))
            )
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            identity = str(index)
            if isinstance(item, Mapping):
                identity = str(item.get("record_id", item.get("group_id", index)))
                if item.get("model_id") is not None:
                    identity += ":" + str(item["model_id"])
            values.update(_flatten_numeric(item, f"{prefix}[{identity}]"))
    elif (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(float(value))
    ):
        values[prefix] = float(value)
    return values


def _summarize_replicates(
    replicates: Sequence[Mapping[str, Any]], n_requested: int
) -> dict[str, Any]:
    successful = [
        row
        for row in replicates
        if row.get("status") == "ok" and isinstance(row.get("observables"), Mapping)
    ]
    vectors = [_flatten_numeric(row["observables"]) for row in successful]
    flattened: dict[str, list[float]] = {}
    for vector in vectors:
        for key, value in vector.items():
            flattened.setdefault(key, []).append(value)
    summaries: dict[str, Any] = {}
    for key, values in flattened.items():
        array = np.asarray(values, dtype=float)
        summaries[key] = {
            "n": int(array.size),
            "denominator": int(n_requested),
            "quantiles": (
                {
                    "q025": float(np.quantile(array, 0.025)),
                    "q50": float(np.quantile(array, 0.5)),
                    "q975": float(np.quantile(array, 0.975)),
                }
                if array.size >= 2
                else None
            ),
            "mean": float(np.mean(array)),
            "sd_ddof1": float(np.std(array, ddof=1)) if array.size >= 2 else None,
            "status": (
                "conditional_eligible_replicate_percentiles_uncalibrated"
                if array.size >= 2
                else "unavailable_single_success"
            ),
        }
    common = sorted(set.intersection(*(set(v) for v in vectors))) if vectors else []
    joint = np.asarray([[v[name] for name in common] for v in vectors], dtype=float)
    covariance = (
        np.atleast_2d(np.cov(joint, rowvar=False, ddof=1)).tolist()
        if len(vectors) >= 2 and common
        else None
    )
    counts = {
        status: sum(row.get("status") == status for row in replicates)
        for status in ("ok", "fit_failed", "bound", "multimodal", "noise_failed")
    }
    return {
        "successful": len(successful),
        "denominator": int(n_requested),
        "counts": counts,
        "metrics": summaries,
        "joint_metric_covariance": {
            "metric_names": common,
            "covariance": covariance,
            "n": len(vectors),
            "denominator": int(n_requested),
            "status": (
                "conditional_eligible_replicates"
                if covariance is not None
                else "unavailable"
            ),
            "missing_metrics": sorted(set(flattened) - set(common)),
        },
        "calibrated_coverage": False,
        "covariance_scope": "scientific scalar quantities and contrasts; sampled curves, coordinates, support counts and duplicated trajectory representations excluded",
        "selection_caveat": "Percentiles/covariance condition on eligible draws; failed, bound, multimodal and noise-failed draws remain in the requested denominator and ledger.",
    }


def moving_block_bootstrap(
    payload: Mapping[str, Any],
    settings: Any,
    *,
    n_replicates: int = 200,
    block_size: int = 8,
    seed: int | None = None,
    shared_across_voltages: bool = True,
    model_id: str | None = None,
    cancel_check: Callable[[], None] | None = None,
    fit_callable: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Residual bootstrap with one replicate-level covariance ledger.

    Every successful replicate re-fits peak, background, and noise parameters,
    then derives all observables and ratios from that same fitted replicate.
    """
    if n_replicates < 1 or block_size < 1:
        raise ValueError("n_replicates and block_size must be positive")
    if seed is None:
        seed = int(getattr(settings, "seed", 0))
    seed = _non_negative_seed(seed)
    fit_group = fit_callable or _fit_group_callable()
    groups = payload.get("groups", []) if isinstance(payload, Mapping) else []
    replicates: list[dict[str, Any]] = []
    grid_policies: list[dict[str, Any]] = []
    selected_model_ids: list[str] = []
    for replicate_index in range(int(n_replicates)):
        if cancel_check is not None:
            cancel_check()
        replicate_rows: list[dict[str, Any]] = []
        status = "ok"
        errors: list[str] = []
        group_occurrences: dict[bytes, int] = {}
        # One perturbed input per group and replicate feeds every voltage and
        # every derived quantity, preserving covariance within a replicate.
        # Draws are keyed by (seed, replicate, group content, record content),
        # so payload order and path-derived ids never select them.
        for group in groups if isinstance(groups, list) else []:
            if not isinstance(group, Mapping):
                continue
            models = group.get("models", {})
            if not isinstance(models, Mapping) or not models:
                status = "fit_failed"
                errors.append("no_model")
                continue
            selected_id = _resolve_model_id(
                models, settings, model_id, operation="moving_block_bootstrap"
            )
            if selected_id not in selected_model_ids:
                selected_model_ids.append(selected_id)
            source_model = models[selected_id]
            selected_settings = _settings_for_model(settings, selected_id)
            try:
                source_records = source_model.get("records", [])
                policy = _grid_policy(source_records, bool(shared_across_voltages))
                grid_policies.append({"group_id": group.get("group_id"), **policy})
                content = _resampled_model(source_model, selected_id)
                group_occurrence = group_occurrences.get(content.group_key, 0)
                group_occurrences[content.group_key] = group_occurrence + 1
                first_native = (
                    content.records[0].native_indices
                    if content.records
                    else np.empty(0, dtype=int)
                )
                shared_pattern = (
                    _block_start_pattern(
                        first_native,
                        block_size,
                        _content_stream(
                            "shared_pattern",
                            seed,
                            replicate_index,
                            content.group_key,
                            group_occurrence=group_occurrence,
                        ),
                    )
                    if policy["effective_shared"] and first_native.size
                    else None
                )
                perturbed = _perturbed_group(
                    group,
                    source_model,
                    content,
                    block_size,
                    seed=seed,
                    replicate_index=replicate_index,
                    group_occurrence=group_occurrence,
                    shared_pattern=shared_pattern,
                )
                fitted_group = fit_group(
                    perturbed, selected_settings, cancel_check=cancel_check
                )
                fitted_models = fitted_group.get("models", {})
                fitted_model = (
                    fitted_models.get(selected_id)
                    if isinstance(fitted_models, Mapping)
                    else None
                )
                row_status, flags = _classify_replicate(fitted_model or {})
                if row_status != "ok":
                    status = row_status if status == "ok" else status
                if fitted_model is not None:
                    observables = derive_model_observables(
                        fitted_group, str(selected_id), fitted_model, settings
                    )
                    replicate_rows.append(
                        {
                            "group_id": group.get("group_id"),
                            "model_id": selected_id,
                            "status": row_status,
                            "flags": flags,
                            "observables": observables,
                            "numerical_state": {
                                "optimizer": fitted_model.get("optimizer"),
                                "noise": fitted_model.get("noise"),
                                "objective": fitted_model.get("objective"),
                                "penalty": fitted_model.get("penalty"),
                                "neg2_log_likelihood": fitted_model.get(
                                    "neg2_log_likelihood"
                                ),
                            },
                        }
                    )
            except CancelledError:
                raise
            except (
                Exception
            ) as exc:  # preserve the failure denominator, never fabricate a draw
                status = "fit_failed" if status == "ok" else status
                errors.append(f"{type(exc).__name__}: {exc}")
        final_status = status if replicate_rows or errors else "fit_failed"
        replicates.append(
            {
                "replicate": replicate_index,
                "status": final_status,
                "rows": replicate_rows,
                "observables": {"groups": replicate_rows},
                "errors": errors,
                "denominator_included": True,
                "eligible_for_summary": final_status == "ok",
            }
        )
    ledger = {
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "method": "moving_block_residual_bootstrap",
        "model_id": (
            selected_model_ids[0]
            if len(selected_model_ids) == 1
            else selected_model_ids
        ),
        "seed": int(seed),
        "seed_derivation": BOOTSTRAP_SEED_DERIVATION,
        "block_size": int(block_size),
        "shared_across_voltages_requested": bool(shared_across_voltages),
        "shared_across_voltages": bool(
            shared_across_voltages
            and all(item.get("effective_shared") for item in grid_policies)
            if grid_policies
            else False
        ),
        "resampling_scope": (
            "shared_across_voltages"
            if shared_across_voltages
            and grid_policies
            and all(item.get("effective_shared") for item in grid_policies)
            else "independent_per_voltage"
        ),
        "native_grid_policy": grid_policies,
        "gap_policy": "compact_native_contiguous_runs; no modulo wrap or cross-gap blocks",
        "refit_each_replicate": {"peaks": True, "background": True, "noise": True},
        "same_replicate_derives": ["observables", "ratios", "reference_registration"],
        "n_requested": int(n_replicates),
        "replicates": replicates,
        "summary": _summarize_replicates(replicates, int(n_replicates)),
        "n_successful": sum(row.get("status") == "ok" for row in replicates),
        "n_failed_or_qualified": sum(row.get("status") != "ok" for row in replicates),
        "reference_covariance": "preserved_within_replicate_point_estimator",
        "scientific_status": "conditional_unvalidated_not_paper_ready",
    }
    return _safe(ledger)


def profile_fixed_interest(
    group: Mapping[str, Any],
    settings: Any,
    parameter: str,
    grid: Sequence[float],
    *,
    model_id: str | None = None,
    fit_callable: Callable[..., Mapping[str, Any]] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Profile one fixed parameter while re-optimizing every nuisance.

    Compare penalized Gaussian likelihood, including its log determinant,
    because each refit re-estimates noise. No automatic confidence interval
    or chi-square cutoff is emitted.
    """
    raw_values = list(grid)
    if not raw_values or any(
        isinstance(value, (bool, np.bool_)) for value in raw_values
    ):
        raise ValueError("grid must contain finite non-boolean numbers")
    values = [float(value) for value in raw_values]
    if not np.all(np.isfinite(values)):
        raise ValueError("grid must contain finite non-boolean numbers")
    fit_group = fit_callable or _fit_group_callable()
    declared_models = tuple(getattr(settings, "models", ()))
    group_models = group.get("models", {}) if isinstance(group, Mapping) else {}
    available = (
        {str(value): None for value in group_models}
        if isinstance(group_models, Mapping) and group_models
        else {str(value): None for value in declared_models}
    )
    selected_id = _resolve_model_id(
        available,
        settings,
        model_id,
        operation="profile_fixed_interest",
    )
    selected_settings = _settings_for_model(settings, selected_id)
    rows = []
    for value in values:
        if cancel_check is not None:
            cancel_check()
        try:
            fitted = fit_group(
                group,
                selected_settings,
                cancel_check=cancel_check,
                fixed_parameters={parameter: value},
            )
            models = fitted.get("models", {})
            selected = models.get(selected_id) if isinstance(models, Mapping) else None
            if selected is None:
                raise ValueError(
                    f"profile_fixed_interest: selected model_id {selected_id!r} missing from fit output"
                )
            row_status, flags = _classify_replicate(selected)
            neg2ll, penalty = selected.get("neg2_log_likelihood"), selected.get(
                "penalty"
            )
            finite_terms = all(
                not isinstance(term, (bool, np.bool_))
                and isinstance(term, (int, float, np.integer, np.floating))
                and np.isfinite(term)
                for term in (neg2ll, penalty)
            )
            criterion = float(neg2ll + penalty) if finite_terms else None
            optimizer = selected.get("optimizer", {})
            noise = selected.get("noise", {})
            eligible = (
                criterion is not None
                and optimizer.get("converged") is True
                and noise.get("converged") is True
                and bool(selected.get("records"))
            )
            rows.append(
                {
                    "value": value,
                    "status": row_status if finite_terms else "criterion_unavailable",
                    "objective": selected.get("objective"),
                    "neg2_log_likelihood": neg2ll,
                    "penalty": penalty,
                    "logdet": selected.get("logdet"),
                    "profile_criterion": criterion,
                    "eligible_for_comparison": eligible,
                    "optimizer_converged": optimizer.get("converged"),
                    "noise_converged": noise.get("converged"),
                    "noise": noise,
                    "flags": flags,
                    "parameters": selected.get("parameters", {}),
                }
            )
        except CancelledError:
            raise
        except Exception as exc:
            rows.append(
                {
                    "value": value,
                    "status": "failed",
                    "objective": None,
                    "neg2_log_likelihood": None,
                    "penalty": None,
                    "logdet": None,
                    "profile_criterion": None,
                    "eligible_for_comparison": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
    usable = [
        row["profile_criterion"] for row in rows if row["eligible_for_comparison"]
    ]
    minimum = min(usable) if usable else None
    for row in rows:
        row["criterion_delta"] = (
            row["profile_criterion"] - minimum
            if row["eligible_for_comparison"] and minimum is not None
            else None
        )
    return {
        "status": (
            "available"
            if len(usable) == len(rows)
            else "partial" if usable else "unavailable"
        ),
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "scientific_status": "conditional_unvalidated_not_paper_ready",
        "model_id": selected_id,
        "parameter": parameter,
        "grid": rows,
        "criterion": "neg2_log_likelihood_plus_penalty",
        "criterion_minimum": minimum,
        "comparison_scope": "optimizer_and_noise_converged_grid_fits; boundary_and_basin_qualifications_retained; no_global_minimum_certification",
        "n_requested": len(rows),
        "n_usable": len(usable),
        "objective_scan": True,
        "noise_reestimated": True,
        "confidence_interval": {"status": "not_automatically_estimated"},
        "nuisance_reoptimized": True,
    }


def _setting_variant(settings: Any, **changes: Any) -> Any:
    if is_dataclass(settings):
        # Preserve dataclass construction and validation errors.  Falling back
        # to setattr would mask them for frozen settings.
        return replace(settings, **changes)
    clone = deepcopy(settings)
    for key, value in changes.items():
        setattr(clone, key, value)
    return clone


def sensitivity_helper(
    group: Mapping[str, Any],
    settings: Any,
    *,
    fit_callable: Callable[..., Mapping[str, Any]] | None = None,
    cancel_check: Callable[[], None] | None = None,
    knot_spacings_cm1: Sequence[float] = (100.0, 150.0, 200.0),
    baseline_penalties: Sequence[float] = (0.1, 1.0, 10.0),
    bounds_delta_cm1: float = 50.0,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Run only comparable candidate/noise-pixel sensitivity variants."""
    fit_group = fit_callable or _fit_group_callable()
    declared_models = tuple(getattr(settings, "models", ()))
    group_models = group.get("models", {}) if isinstance(group, Mapping) else {}
    available_models = (
        {str(value): None for value in group_models}
        if isinstance(group_models, Mapping) and group_models
        else {str(value): None for value in declared_models}
    )
    selected_id = _resolve_model_id(
        available_models, settings, model_id, operation="sensitivity_helper"
    )
    comparison = "same_candidates_same_noise_pixels"
    variants: list[
        tuple[
            str,
            dict[str, Any] | None,
            dict[str, Any] | None,
            str | None,
        ]
    ] = []
    for spacing in knot_spacings_cm1:
        try:
            value: Any = float(spacing)
            suffix = f"{value:g}"
        except (TypeError, ValueError, OverflowError):
            value = spacing
            suffix = str(spacing)
        variants.append(
            (f"knot_spacing_{suffix}", {"knot_spacing_cm1": value}, None, None)
        )
    for penalty in baseline_penalties:
        try:
            value = float(penalty)
            suffix = f"{value:g}"
        except (TypeError, ValueError, OverflowError):
            value = penalty
            suffix = str(penalty)
        variants.append(
            (f"baseline_penalty_{suffix}", {"baseline_penalty": value}, None, None)
        )
    variants.append(
        ("polynomial_cubic", {"background": "polynomial_cubic"}, None, None)
    )

    bands = list(getattr(settings, "bands", ()))
    if bands:
        bounds_error: str | None = None
        bounds_changes: dict[str, Any] | None = None
        bounds_audit: dict[str, Any] | None = None
        try:
            delta = float(bounds_delta_cm1)
            if not np.isfinite(delta) or delta < 0.0:
                raise ValueError(
                    "bounds_delta_cm1 must be a finite non-negative number"
                )
            window = tuple(float(value) for value in settings.window_cm1)
            cc_window = tuple(float(value) for value in settings.cc_window_cm1)
            expanded = []
            band_audits = []
            for band in bands:
                low, high = (float(value) for value in band.bounds_cm1)
                requested = (low - delta, high + delta)
                role_id = canonical_role(band.role)
                if role_id in {"CC_low", "CC_mid", "CC_high"}:
                    role_window = cc_window
                    role_window_name = "cc_window_cm1"
                else:
                    role_window = window
                    role_window_name = "window_cm1"
                effective = (
                    max(requested[0], role_window[0]),
                    min(requested[1], role_window[1]),
                )
                if not effective[0] < effective[1]:
                    raise ValueError(
                        f"{band.role}: expanded bounds do not intersect "
                        f"{role_window_name}"
                    )
                expanded.append(replace(band, bounds_cm1=effective))
                band_audits.append(
                    {
                        "role": band.role,
                        "candidate_id": band.candidate_id,
                        "role_window": role_window_name,
                        "role_window_cm1": list(role_window),
                        "requested_bounds_cm1": list(requested),
                        "effective_bounds_cm1": list(effective),
                        "clipped": effective != requested,
                    }
                )
            bounds_changes = {"bands": tuple(expanded)}
            bounds_audit = {
                "requested_delta_cm1": delta,
                "measurement_window_cm1": list(window),
                "cc_window_cm1": list(cc_window),
                "bands": band_audits,
            }
            bounds_suffix = f"{delta:g}"
        except Exception as exc:
            bounds_suffix = str(bounds_delta_cm1)
            bounds_error = f"{type(exc).__name__}: {exc}"
        variants.append(
            (
                f"bounds_plus_minus_{bounds_suffix}",
                bounds_changes,
                bounds_audit,
                bounds_error,
            )
        )

    results = []
    for variant_id, changes, bounds_audit, construction_error in variants:
        if cancel_check is not None:
            cancel_check()
        if construction_error is not None:
            row = {
                "variant": variant_id,
                "comparison": comparison,
                "model_id": selected_id,
                "status": "failed",
                "reason": construction_error,
            }
        else:
            try:
                if changes is None:
                    raise ValueError("variant settings are unavailable")
                variant_settings = _setting_variant(settings, **changes)
                selected_variant_settings = _settings_for_model(
                    variant_settings, selected_id
                )
                fitted = fit_group(
                    group, selected_variant_settings, cancel_check=cancel_check
                )
                row = {
                    "variant": variant_id,
                    "comparison": comparison,
                    "model_id": selected_id,
                    "status": "available",
                    "payload": fitted,
                }
            except CancelledError:
                raise
            except Exception as exc:
                row = {
                    "variant": variant_id,
                    "comparison": comparison,
                    "model_id": selected_id,
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
        if bounds_audit is not None:
            row["bounds_audit"] = bounds_audit
        results.append(row)
    return {
        "status": "available",
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "protocol": "same_candidate_discovery_and_same_noise_pixels",
        "model_id": selected_id,
        "variants": results,
        "domain_difference": "A variant using a different measured domain or newly discovered candidates is not this sensitivity protocol and must be labelled separately.",
    }


def _find_role_index(settings: Any, role_or_candidate: str) -> int | None:
    token = str(role_or_candidate)
    for index, band in enumerate(getattr(settings, "bands", ())):
        if isinstance(band, Mapping):
            role = band.get("role", "")
            candidate = band.get("candidate_id", "")
        else:
            role = getattr(band, "role", "")
            candidate = getattr(band, "candidate_id", "")
        if token in {str(role), str(candidate)} or (
            isinstance(role, str) and canonical_role(token) == canonical_role(role)
        ):
            return index
    return None


def _candidate_records(
    group: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> list[Any]:
    """Build raw-like SpectralRecord objects for the production detector."""
    from .types import SpectralRecord

    identity = (
        group.get("identity", {})
        if isinstance(group.get("identity", {}), Mapping)
        else {}
    )
    spot = str(identity.get("source_spot_id", identity.get("spot_label", "injection")))
    output = []
    for record in records:
        metadata = (
            dict(record.get("metadata", {}))
            if isinstance(record.get("metadata", {}), Mapping)
            else {}
        )
        # Candidate discovery receives the same raw x/y values, while its
        # in-memory admission contract requires increasing synthetic labels.
        # Original fit-native labels remain untouched in the fit trial.
        native = np.arange(len(record.get("x", [])), dtype=int)
        metadata.update(
            {
                "source_kind": "synthetic",
                "native_indices": native.tolist(),
                "voltage_kind": "applied",
                "is_voltage_applied": True,
                "voltage_type": "V",
                "metal_group_path": identity.get(
                    "metal", metadata.get("metal_group_path", "Ag")
                ),
                "sam_compound": identity.get(
                    "compound", metadata.get("sam_compound", "synthetic_injection")
                ),
            }
        )
        output.append(
            SpectralRecord(
                filepath=str(record.get("record_id")),
                datetime=None,
                voltage=float(record.get("voltage")),
                suffix=0,
                spot_folder=spot,
                spot_letter=None,
                wavenumbers=np.asarray(record.get("x", []), dtype=float).copy(),
                intensities=np.asarray(record.get("y", []), dtype=float).copy(),
                metadata=metadata,
            )
        )
    return output


def _production_candidate_detector(
    group: Mapping[str, Any],
    settings: Any,
    cancel_check: Callable[[], None] | None = None,
) -> Mapping[str, Any]:
    """Run the production candidate detector with the input helper's profile."""
    from .candidate_discovery import discover_peak_candidates
    from .config import built_in_acquisition_profile, derive_acquisition_profile
    from .potential_response_inputs import review_records, strict_json

    records = group.get("records", []) if isinstance(group, Mapping) else []
    spectral_records = _candidate_records(group, records)
    audit = review_records(spectral_records, cancel_check)
    excluded = {row["record_id"] for row in audit["exclusions"]}
    admitted = [
        record for record in spectral_records if record.filepath not in excluded
    ]
    if not admitted:
        raise ValueError("candidate detector has no admitted synthetic raw records")
    base = built_in_acquisition_profile()
    window = tuple(float(value) for value in settings.window_cm1)
    profile = derive_acquisition_profile(
        base,
        region_search=replace(
            base.region_search,
            search_range_cm1=window,
            candidate_filter_cm1=window,
        ),
    )
    candidates = discover_peak_candidates(admitted, profile, cancel_check=cancel_check)
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": audit["input_sha256"],
        "source_review": audit,
        "window_cm1": list(window),
        "candidate_set": strict_json(asdict(candidates)),
        "role_status": "unassigned_requires_explicit_confirmation",
        "discovery_only": True,
        "fit_input_preprocessing": "none",
    }


def _candidate_detection(
    discovery: Mapping[str, Any],
    target_bounds: tuple[float, float],
    record_ids: Sequence[str],
) -> dict[str, Any]:
    """Match detector candidates to reviewed role bounds and record IDs."""
    candidate_set = (
        discovery.get("candidate_set", {}) if isinstance(discovery, Mapping) else {}
    )
    candidates = (
        candidate_set.get("candidates", [])
        if isinstance(candidate_set, Mapping)
        else []
    )
    low, high = target_bounds
    per_record: dict[str, list[dict[str, Any]]] = {
        str(record_id): [] for record_id in record_ids
    }
    matched_candidates: list[dict[str, Any]] = []
    for candidate in candidates if isinstance(candidates, Sequence) else ():
        if not isinstance(candidate, Mapping):
            continue
        center = candidate.get("center_cm1")
        if (
            not isinstance(center, (int, float, np.integer, np.floating))
            or not low <= float(center) <= high
        ):
            continue
        candidate_item = {
            "candidate_id": candidate.get("candidate_id"),
            "center_cm1": float(center),
            "width_cm1": candidate.get("width_cm1"),
            "flags": list(candidate.get("flags", ())),
        }
        matched_candidates.append(candidate_item)
        observations = candidate.get("observations", ())
        for observation in observations if isinstance(observations, Sequence) else ():
            if not isinstance(observation, Mapping):
                continue
            record_id = str(observation.get("record_id"))
            if record_id in per_record:
                per_record[record_id].append(
                    {
                        **candidate_item,
                        "observation": dict(observation),
                    }
                )
    observed_record_ids = [record_id for record_id, rows in per_record.items() if rows]
    return {
        "status": "available",
        "detected": bool(observed_record_ids),
        "target_bounds_cm1": [float(low), float(high)],
        "matched_candidates": matched_candidates,
        "per_record_observations": per_record,
        "observed_record_ids": observed_record_ids,
        "record_denominator": len(per_record),
        "match_policy": "reviewed_target_role_bounds_and_candidate_observations_record_id",
    }


def _component_rows(record: Mapping[str, Any], n_roles: int) -> np.ndarray:
    x = np.asarray(record.get("x", []), dtype=float)
    components = np.asarray(record.get("components", []), dtype=float)
    if components.shape == (n_roles, x.size):
        return components
    if components.shape == (x.size, n_roles):
        return components.T
    raise ValueError("source fit does not retain target component curves")


def _injection_record_arrays(
    record: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the native x, labels, fit and residual an injection trial reads."""
    x = np.asarray(record.get("x", []), dtype=float)
    native = np.asarray(record.get("native_indices", np.arange(x.size)), dtype=int)
    fitted = np.asarray(record.get("fitted", []), dtype=float)
    residual = np.asarray(record.get("residual", []), dtype=float)
    return x, native, fitted, residual


def _detection_curve(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    points = sorted(
        (cell for cell in cells if not bool(cell.get("control"))),
        key=lambda cell: float(cell["area"]),
    )
    curve = [
        {
            "area": float(cell["area"]),
            "detection_probability": cell.get("detection_probability"),
            "requested_denominator": cell.get("requested_denominator"),
            "failed_denominator": cell.get("failed_denominator"),
            "eligible_denominator": cell.get("eligible_denominator"),
        }
        for cell in points
    ]
    bracket = None
    for lower, upper in zip(curve, curve[1:]):
        lower_probability = lower.get("detection_probability")
        upper_probability = upper.get("detection_probability")
        if (
            isinstance(lower_probability, (int, float))
            and isinstance(upper_probability, (int, float))
            and float(lower_probability) < 0.95 <= float(upper_probability)
            and float(upper["area"]) > float(lower["area"])
        ):
            fraction = (0.95 - float(lower_probability)) / (
                float(upper_probability) - float(lower_probability)
            )
            bracket = {
                "lower_area": float(lower["area"]),
                "upper_area": float(upper["area"]),
                "lower_probability": float(lower_probability),
                "upper_probability": float(upper_probability),
                "detection95_intensity": float(
                    lower["area"]
                    + fraction * (float(upper["area"]) - float(lower["area"]))
                ),
                "status": "available",
            }
            break
    if bracket is None:
        detection95 = {
            "status": "unavailable",
            "reason": "requested_area_grid_does_not_bracket_95_percent_detection",
            "detection95_intensity": None,
        }
    else:
        detection95 = bracket
    return {
        "center_cm1": points[0].get("center") if points else None,
        "width_cm1": points[0].get("width") if points else None,
        "asymmetry": points[0].get("asymmetry") if points else None,
        "points": curve,
        "detection95": detection95,
        "upper_limit_not_estimated": True,
    }


def injection_recovery(
    group: Mapping[str, Any],
    settings: Any,
    *,
    center_grid: Sequence[float],
    width_grid: Sequence[float],
    asymmetry_grid: Sequence[float],
    area_grid: Sequence[float],
    target_role: str,
    seed: int | None = None,
    n_replicates: int = 1,
    model_id: str | None = None,
    block_size: int = 8,
    fit_callable: Callable[..., Mapping[str, Any]] | None = None,
    candidate_detector: Callable[..., Mapping[str, Any]] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run same-detector Ag injection recovery over declared parameter cells.

    Each replicate first removes the fitted target component, then adds fresh
    centred moving-block residual noise on the fitted null background, then
    injects a unit-area observed profile.  Candidate discovery and fitting are
    both executed for every trial; numerical/detector failures are unavailable,
    never nondetections.  ``detection95`` is a bracketed detection intensity,
    not a confidence upper limit.
    """
    center_grid = tuple(center_grid)
    width_grid = tuple(width_grid)
    asymmetry_grid = tuple(asymmetry_grid)
    area_grid = tuple(area_grid)
    if not center_grid or not width_grid or not asymmetry_grid or not area_grid:
        raise ValueError(
            "center_grid, width_grid, asymmetry_grid, and area_grid must be non-empty"
        )
    if type(n_replicates) is not int or n_replicates < 1:
        raise ValueError("n_replicates must be a positive integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not any(float(area) == 0.0 for area in area_grid):
        raise ValueError("area_grid must include a zero-area uninjected control")
    role_index = _find_role_index(settings, target_role)
    if role_index is None:
        raise ValueError(f"unknown target role {target_role!r}")
    bands = tuple(getattr(settings, "bands", ()))
    band = bands[role_index]
    if isinstance(band, Mapping):
        target_bounds = tuple(float(value) for value in band["bounds_cm1"])
        reviewed_candidate_id = str(band["candidate_id"])
    else:
        target_bounds = tuple(float(value) for value in band.bounds_cm1)
        reviewed_candidate_id = str(band.candidate_id)
    identity = (
        group.get("identity", {})
        if isinstance(group.get("identity", {}), Mapping)
        else {}
    )
    metal = str(identity.get("metal", "unknown"))
    if metal.casefold() != "ag":
        return {
            "status": "unavailable",
            "reason": "injection_recovery_protocol_is_declared_for_Ag_only",
            "metal": metal,
            "upper_limit_not_estimated": True,
        }
    source_models = group.get("models", {})
    if not isinstance(source_models, Mapping) or not source_models:
        raise ValueError("injection recovery requires a fitted source model")
    selected_id = _resolve_model_id(
        source_models, settings, model_id, operation="injection_recovery"
    )
    source_model = source_models[selected_id]
    source_records = (
        source_model.get("records", []) if isinstance(source_model, Mapping) else []
    )
    if (
        not isinstance(source_records, Sequence)
        or isinstance(source_records, (str, bytes))
        or not source_records
    ):
        raise ValueError("injection recovery requires fitted native records")
    selected_settings = _settings_for_model(settings, selected_id)
    seed_value = _non_negative_seed(
        getattr(settings, "seed", 0) if seed is None else seed
    )
    fit_group = fit_callable or _fit_group_callable()
    detector = candidate_detector or _production_candidate_detector
    cases: list[dict[str, Any]] = []
    cell_occurrences: dict[tuple[float, float, float, float], int] = {}
    for center, width, asymmetry, area in itertools.product(
        center_grid, width_grid, asymmetry_grid, area_grid
    ):
        center_value, width_value, asymmetry_value, area_value = map(
            float, (center, width, asymmetry, area)
        )
        # A repeated grid value is another trial, so it needs its own draws.
        cell_values = (center_value, width_value, asymmetry_value, area_value)
        cell_occurrence = cell_occurrences.get(cell_values, 0)
        cell_occurrences[cell_values] = cell_occurrence + 1
        if area_value < 0.0:
            raise ValueError("area grid must be non-negative")
        for replicate in range(n_replicates):
            if cancel_check is not None:
                cancel_check()
            trial_base = {
                "center": center_value,
                "width": width_value,
                "asymmetry": asymmetry_value,
                "area": area_value,
                "control": area_value == 0.0,
                "replicate": replicate,
                "requested_replicates": n_replicates,
                "reviewed_target_role": target_role,
                "reviewed_candidate_id": reviewed_candidate_id,
                "target_bounds_cm1": list(target_bounds),
                "upper_limit_not_estimated": True,
            }
            injected_group = {
                "group_id": group.get("group_id", "injection-recovery"),
                "identity": deepcopy(group.get("identity", {})),
                "records": [],
            }
            source_record_ids: list[str] = []
            try:
                source_arrays = [
                    _injection_record_arrays(source_record)
                    for source_record in source_records
                ]
                record_keys = [
                    _record_content_key(
                        source_record.get("voltage"),
                        x,
                        source_record.get("y", []),
                        native,
                    )
                    for source_record, (x, native, _fitted, _residual) in zip(
                        source_records, source_arrays
                    )
                ]
                group_key = _group_content_key(selected_id, record_keys)
                for source_record, arrays, record_key, record_occurrence in zip(
                    source_records,
                    source_arrays,
                    record_keys,
                    _key_occurrences(record_keys),
                ):
                    x, native, fitted, residual = arrays
                    components = _component_rows(source_record, len(bands))
                    if fitted.shape != x.shape or residual.shape != x.shape:
                        raise ValueError(
                            "source fit fitted/residual arrays do not match native x"
                        )
                    null_curve = fitted - components[role_index]
                    centred_residual = (
                        residual - float(np.mean(residual))
                        if residual.size
                        else residual
                    )
                    # Fresh noise per (cell, replicate, record content), so
                    # neither grid declaration order nor file names select it.
                    noise = _resample_residual(
                        centred_residual,
                        block_size,
                        _content_stream(
                            "injection",
                            seed_value,
                            replicate,
                            group_key,
                            record_key=record_key,
                            record_occurrence=record_occurrence,
                            cell=(*cell_values, float(cell_occurrence)),
                        ),
                        native_indices=native,
                    )
                    injected_y = (
                        null_curve
                        + noise
                        + area_value
                        * observed_pseudo_voigt_unit_area(
                            x,
                            center_value,
                            width_value,
                            float(
                                np.asarray(
                                    source_record.get(
                                        "eta", [getattr(settings, "eta", 0.5)]
                                    ),
                                    dtype=float,
                                ).reshape(-1)[role_index]
                            ),
                            asymmetry=asymmetry_value,
                        )
                    )
                    record_id = str(source_record.get("record_id"))
                    source_record_ids.append(record_id)
                    injected_group["records"].append(
                        {
                            key: deepcopy(source_record.get(key))
                            for key in (
                                "record_id",
                                "voltage",
                                "x",
                                "native_indices",
                                "metadata",
                                "timestamp",
                            )
                            if key in source_record
                        }
                        | {"y": injected_y.tolist()}
                    )
                try:
                    discovery = detector(injected_group, settings, cancel_check)
                    if not isinstance(discovery, Mapping):
                        raise TypeError(
                            "candidate detector must return a mapping payload"
                        )
                    detection = _candidate_detection(
                        discovery, target_bounds, source_record_ids
                    )
                    detector_status = "available"
                except CancelledError:
                    raise
                except Exception as exc:
                    detection = {
                        "status": "unavailable",
                        "detected": None,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "per_record_observations": {},
                        "target_bounds_cm1": list(target_bounds),
                        "match_policy": "reviewed_target_role_bounds_and_candidate_observations_record_id",
                    }
                    detector_status = "failed"
                try:
                    fitted_group = fit_group(
                        injected_group, selected_settings, cancel_check=cancel_check
                    )
                    fitted_models = fitted_group.get("models", {})
                    fitted = (
                        fitted_models.get(selected_id)
                        if isinstance(fitted_models, Mapping)
                        else None
                    )
                    if not isinstance(fitted, Mapping):
                        raise ValueError(
                            f"selected model {selected_id!r} missing from fit output"
                        )
                    fit_status, flags = _classify_replicate(fitted)
                except CancelledError:
                    raise
                except Exception as exc:
                    fitted = None
                    fit_status = "fit_failed"
                    flags = []
                    fit_error = f"{type(exc).__name__}: {exc}"
                else:
                    fit_error = None
                estimates: list[tuple[float, float | None]] = []
                if isinstance(fitted, Mapping):
                    for fitted_record in fitted.get("records", []):
                        areas = np.asarray(
                            fitted_record.get("areas", []), dtype=float
                        ).reshape(-1)
                        centers = np.asarray(
                            fitted_record.get("centers_cm1", []), dtype=float
                        ).reshape(-1)
                        if (
                            role_index < areas.size
                            and np.isfinite(areas[role_index])
                            and areas[role_index] > 0.0
                        ):
                            estimate_center = (
                                float(centers[role_index])
                                if role_index < centers.size
                                and np.isfinite(centers[role_index])
                                else None
                            )
                            estimates.append(
                                (float(areas[role_index]), estimate_center)
                            )
                eligible = fit_status == "ok" and detector_status == "available"
                detected = bool(detection.get("detected")) if eligible else None
                estimated_area = (
                    float(np.mean([item[0] for item in estimates]))
                    if estimates
                    else None
                )
                center_values = [item[1] for item in estimates if item[1] is not None]
                estimated_center = (
                    float(np.mean(center_values)) if center_values else None
                )
                cases.append(
                    {
                        **trial_base,
                        "status": (
                            "ok"
                            if eligible
                            else (
                                "detector_failed"
                                if detector_status != "available"
                                else fit_status
                            )
                        ),
                        "fit_status": fit_status,
                        "detector_status": detector_status,
                        "flags": flags,
                        "eligible": eligible,
                        "detected": detected,
                        "candidate_detection": detection,
                        "estimated_center": estimated_center,
                        "estimated_area": estimated_area,
                        "fit_error": fit_error,
                    }
                )
            except CancelledError:
                raise
            except Exception as exc:
                cases.append(
                    {
                        **trial_base,
                        "status": "numerical_failure",
                        "fit_status": "numerical_failure",
                        "detector_status": "not_run",
                        "flags": [],
                        "eligible": False,
                        "detected": None,
                        "candidate_detection": {
                            "status": "unavailable",
                            "reason": "trial_setup_failed",
                        },
                        "estimated_center": None,
                        "estimated_area": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    cells: dict[tuple[float, float, float, float], dict[str, Any]] = {}
    for case in cases:
        key = (case["center"], case["width"], case["asymmetry"], case["area"])
        cell = cells.setdefault(
            key,
            {
                "center": case["center"],
                "width": case["width"],
                "asymmetry": case["asymmetry"],
                "area": case["area"],
                "control": case["control"],
                "requested_denominator": 0,
                "failed_denominator": 0,
                "fit_failed_denominator": 0,
                "detector_failed_denominator": 0,
                "eligible_denominator": 0,
                "detected_count": 0,
                "bias_denominator": 0,
                "center_biases": [],
                "area_biases": [],
            },
        )
        cell["requested_denominator"] += 1
        if not case["eligible"]:
            cell["failed_denominator"] += 1
            if case.get("fit_status") != "ok":
                cell["fit_failed_denominator"] += 1
            if case.get("detector_status") != "available":
                cell["detector_failed_denominator"] += 1
            continue
        cell["eligible_denominator"] += 1
        if case["detected"] is True:
            cell["detected_count"] += 1
            if case["estimated_center"] is not None:
                cell["center_biases"].append(
                    float(case["estimated_center"] - case["center"])
                )
            if case["estimated_area"] is not None:
                cell["area_biases"].append(float(case["estimated_area"] - case["area"]))
            if (
                case["estimated_center"] is not None
                or case["estimated_area"] is not None
            ):
                cell["bias_denominator"] += 1
    cell_rows: list[dict[str, Any]] = []
    for cell in cells.values():
        eligible = int(cell.pop("eligible_denominator"))
        detected_count = int(cell.pop("detected_count"))
        center_biases = list(cell.pop("center_biases"))
        area_biases = list(cell.pop("area_biases"))
        cell["eligible_denominator"] = eligible
        cell["detected_count"] = detected_count
        cell["detection_probability"] = (
            float(detected_count / eligible) if eligible else None
        )
        cell["center_bias_mean_detected"] = (
            float(np.mean(center_biases)) if center_biases else None
        )
        cell["area_bias_mean_detected"] = (
            float(np.mean(area_biases)) if area_biases else None
        )
        cell["center_bias_denominator"] = len(center_biases)
        cell["area_bias_denominator"] = len(area_biases)
        cell["bias_denominator"] = int(cell.pop("bias_denominator"))
        cell["n_requested"] = int(cell["requested_denominator"])
        cell["n_failed"] = int(cell["failed_denominator"])
        cell["n_eligible"] = eligible
        cell["n_detected"] = detected_count
        cell["n_center_bias"] = len(center_biases)
        cell["n_area_bias"] = len(area_biases)
        cell["status"] = (
            "available"
            if eligible
            else "unavailable_no_eligible_fit_and_detector_trials"
        )
        cell_rows.append(cell)
    curves: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    for cell in cell_rows:
        key = (cell["center"], cell["width"], cell["asymmetry"])
        curves.setdefault(key, []).append(cell)
    curve_rows = [_detection_curve(rows) for rows in curves.values()]
    controls = [cell for cell in cell_rows if cell["control"]]
    injections = [cell for cell in cell_rows if not cell["control"]]
    all_eligible_controls = sum(int(cell["eligible_denominator"]) for cell in controls)
    detected_controls = sum(int(cell["detected_count"]) for cell in controls)
    all_eligible_injections = sum(
        int(cell["eligible_denominator"]) for cell in injections
    )
    detected_injections = sum(int(cell["detected_count"]) for cell in injections)
    bias_rows = [
        case for case in cases if case.get("eligible") and case.get("detected") is True
    ]
    return _safe(
        {
            "status": "available",
            "scientific_status": "conditional_unvalidated_not_paper_ready",
            "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
            "protocol": "unit_area_observed_profile_injection_same_production_candidate_detector",
            "seed": seed_value,
            "seed_derivation": BOOTSTRAP_SEED_DERIVATION,
            "n_replicates": int(n_replicates),
            "block_size": int(block_size),
            "metal_scope": "Ag",
            "target_role": target_role,
            "model_id": selected_id,
            "reviewed_candidate_id": reviewed_candidate_id,
            "target_bounds_cm1": list(target_bounds),
            "detector": "sers_core.candidate_discovery.discover_peak_candidates",
            "detector_input_helper": "sers_core.potential_response_inputs.discover_potential_response_candidates",
            "detector_profile": "built_in_acquisition_profile_then_derive_acquisition_profile",
            "detector_match_policy": "reviewed_target_role_bounds_and_per_record_observations_record_id",
            "null_generation": "target_component_removed_fitted_background_plus_fresh_centered_native_contiguous_block_residual_noise_then_unit_area_injection",
            "grids": {
                "center_cm1": [float(value) for value in center_grid],
                "width_cm1": [float(value) for value in width_grid],
                "asymmetry": [float(value) for value in asymmetry_grid],
                "area": [float(value) for value in area_grid],
            },
            "zero_area_control_included": any(cell["control"] for cell in cell_rows),
            "cases": cases,
            "cells": cell_rows,
            "detection_curves": curve_rows,
            "metrics": {
                "false_positive_rate": (
                    float(detected_controls / all_eligible_controls)
                    if all_eligible_controls
                    else None
                ),
                "false_positive_requested_denominator": sum(
                    int(cell["requested_denominator"]) for cell in controls
                ),
                "false_positive_n_requested": sum(
                    int(cell["requested_denominator"]) for cell in controls
                ),
                "false_positive_failed_denominator": sum(
                    int(cell["failed_denominator"]) for cell in controls
                ),
                "false_positive_fit_failed_denominator": sum(
                    int(cell["fit_failed_denominator"]) for cell in controls
                ),
                "false_positive_detector_failed_denominator": sum(
                    int(cell["detector_failed_denominator"]) for cell in controls
                ),
                "false_positive_eligible_denominator": all_eligible_controls,
                "false_positive_n_eligible": all_eligible_controls,
                "detection_probability": (
                    float(detected_injections / all_eligible_injections)
                    if all_eligible_injections
                    else None
                ),
                "detection_requested_denominator": sum(
                    int(cell["requested_denominator"]) for cell in injections
                ),
                "detection_n_requested": sum(
                    int(cell["requested_denominator"]) for cell in injections
                ),
                "detection_failed_denominator": sum(
                    int(cell["failed_denominator"]) for cell in injections
                ),
                "detection_fit_failed_denominator": sum(
                    int(cell["fit_failed_denominator"]) for cell in injections
                ),
                "detection_detector_failed_denominator": sum(
                    int(cell["detector_failed_denominator"]) for cell in injections
                ),
                "detection_eligible_denominator": all_eligible_injections,
                "detection_n_eligible": all_eligible_injections,
                "center_bias_mean_detected": (
                    float(
                        np.mean(
                            [
                                case["estimated_center"] - case["center"]
                                for case in bias_rows
                                if case.get("estimated_center") is not None
                            ]
                        )
                    )
                    if any(
                        case.get("estimated_center") is not None for case in bias_rows
                    )
                    else None
                ),
                "area_bias_mean_detected": (
                    float(
                        np.mean(
                            [
                                case["estimated_area"] - case["area"]
                                for case in bias_rows
                                if case.get("estimated_area") is not None
                            ]
                        )
                    )
                    if any(case.get("estimated_area") is not None for case in bias_rows)
                    else None
                ),
                "center_bias_denominator_detected": sum(
                    1 for case in bias_rows if case.get("estimated_center") is not None
                ),
                "area_bias_denominator_detected": sum(
                    1 for case in bias_rows if case.get("estimated_area") is not None
                ),
                "bias_denominator_detected": len(bias_rows),
                "bias_requested_denominator": len(cases),
            },
            "upper_limit_not_estimated": True,
            "au_template_frozen_as_truth": False,
        }
    )


__all__ = [
    "moving_block_indices",
    "moving_block_bootstrap",
    "profile_fixed_interest",
    "sensitivity_helper",
    "injection_recovery",
]
