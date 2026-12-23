"""Bind settings and metadata to validated JSON and exact source bytes."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence

from .potential_response_types import PotentialResponseSettings


@dataclass(frozen=True, slots=True)
class PotentialJSONFileBinding:
    """Immutable byte identity for a settings/metadata JSON source file."""

    field: str
    path: str
    sha256: str
    byte_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("Potential JSON binding field must be non-empty")
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("Potential JSON binding path must be non-empty")
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ValueError("Potential JSON binding sha256 must be lowercase SHA-256")
        if type(self.byte_size) is not int or self.byte_size < 0:
            raise ValueError("Potential JSON binding byte_size must be non-negative")
        object.__setattr__(self, "field", self.field.strip())
        object.__setattr__(
            self, "path", str(Path(self.path).expanduser().resolve(strict=False))
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "path": self.path,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
        }


def _cancel(cancel_check: Any) -> None:
    if cancel_check is not None:
        cancel_check()


def _normalise_json_object(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must contain a JSON object")
    try:
        encoded = json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        parsed = json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{field_name} must contain finite JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must contain a JSON object")
    return parsed


def _read_json_argument_with_binding(
    value: Any,
    field_name: str,
) -> tuple[dict[str, Any], PotentialJSONFileBinding | None]:
    """Read one JSON object and retain byte identity for file-backed input."""
    if isinstance(value, Mapping):
        return _normalise_json_object(value, field_name), None
    if value is None:
        raise ValueError(f"{field_name} is required")
    if isinstance(value, Path):
        candidate = value.expanduser()
        is_inline = False
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} must not be empty")
        # Prefer inline JSON, but preserve valid relative paths whose names
        # happen to begin with a JSON delimiter.
        is_inline = text.startswith("{") or text.startswith("[")
        candidate = None
        if is_inline:
            try:
                probe = Path(text).expanduser()
                if probe.is_file():
                    candidate, is_inline = probe, False
            except OSError:
                pass
        else:
            candidate = Path(text).expanduser()
    else:
        raise ValueError(f"{field_name} must be a JSON object, path, or JSON text")

    if candidate is not None:
        try:
            if candidate.is_symlink():
                raise ValueError(
                    f"{field_name} source symlink must be resolved explicitly"
                )
            if candidate.is_file():
                path = candidate.resolve(strict=True)
                raw = path.read_bytes()
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"{field_name} must be a readable JSON object"
                    ) from exc
                payload = _normalise_json_object(parsed, field_name)
                return payload, PotentialJSONFileBinding(
                    field=field_name,
                    path=str(path),
                    sha256=sha256(raw).hexdigest(),
                    byte_size=len(raw),
                )
        except OSError as exc:
            raise ValueError(f"{field_name} must be a readable JSON object") from exc

    # Non-file strings are accepted only when they themselves contain JSON.
    text = str(value).strip()
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a readable JSON object or file path"
        ) from exc
    return _normalise_json_object(parsed, field_name), None


def _read_json_argument(value: Any, field_name: str) -> Mapping[str, Any]:
    payload, _binding = _read_json_argument_with_binding(value, field_name)
    return payload


def load_potential_response_settings_with_provenance(
    value: Any,
) -> tuple[PotentialResponseSettings, PotentialJSONFileBinding | None]:
    """Load settings and retain a binding when the input is a JSON file."""
    if isinstance(value, PotentialResponseSettings):
        return value, None
    payload, binding = _read_json_argument_with_binding(value, "settings")
    return PotentialResponseSettings.from_dict(payload), binding


def load_potential_response_settings(value: Any) -> PotentialResponseSettings:
    """Load and validate a frozen potential-response settings object."""
    settings, _binding = load_potential_response_settings_with_provenance(value)
    return settings


def load_potential_response_metadata_with_provenance(
    value: Any,
) -> tuple[dict[str, Any], PotentialJSONFileBinding | None]:
    """Load metadata overrides and retain a binding for file-backed JSON."""
    if value is None:
        return {}, None
    payload, binding = _read_json_argument_with_binding(value, "metadata")
    return payload, binding


def load_potential_response_metadata(value: Any) -> dict[str, Any]:
    """Load optional metadata overrides as a detached finite JSON object."""
    payload, _binding = load_potential_response_metadata_with_provenance(value)
    return payload


def _binding_dict(
    value: PotentialJSONFileBinding | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(value, PotentialJSONFileBinding):
        return value.to_dict()
    if not isinstance(value, Mapping):
        raise ValueError("Potential ancillary binding must be an object")
    required = {"field", "path", "sha256", "byte_size"}
    missing = required - set(value)
    if missing:
        raise ValueError(f"Potential ancillary binding is missing {sorted(missing)[0]}")
    binding = PotentialJSONFileBinding(
        field=str(value["field"]),
        path=str(value["path"]),
        sha256=str(value["sha256"]),
        byte_size=value["byte_size"],
    )
    return binding.to_dict()


def verify_potential_response_ancillary_bindings(
    bindings: Sequence[PotentialJSONFileBinding | Mapping[str, Any]],
    *,
    cancel_check: Any = None,
) -> None:
    """Recheck settings/metadata JSON bytes before each lifecycle boundary."""
    for value in bindings:
        _cancel(cancel_check)
        binding = _binding_dict(value)
        path = Path(binding["path"])
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} is missing or symlinked"
            )
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} is unreadable"
            ) from exc
        actual = sha256(raw).hexdigest()
        if len(raw) != binding["byte_size"] or actual != binding["sha256"]:
            raise ValueError(
                f"Potential ancillary file changed since capture: {binding['field']} ({path})"
            )
    _cancel(cancel_check)


def attach_potential_response_ancillary_bindings(
    review: Mapping[str, Any],
    bindings: Sequence[PotentialJSONFileBinding | Mapping[str, Any]],
) -> dict[str, Any]:
    """Attach detached ancillary identities without changing input_sha256."""
    output = deepcopy(dict(review))
    values = [_binding_dict(value) for value in bindings]
    if values:
        output["ancillary_bindings"] = values
    else:
        output.pop("ancillary_bindings", None)
    return output
