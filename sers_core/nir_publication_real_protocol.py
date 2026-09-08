"""Frozen protocol projection for the real-data comparison."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping

from .nir_publication_corpus_types import FrozenCorpusProtocol, PublicationCorpusError
from .nir_publication_protocol_fields import array, integer, mapping, required, text
from .nir_publication_real_bootstrap import BootstrapSpec
from .nir_publication_real_types import AcceptanceDirection
from .nir_publication_types import JsonValue


@dataclass(frozen=True, slots=True)
class RealProtocol:
    thresholds: Mapping[str, int | float]
    directions: Mapping[str, AcceptanceDirection]
    reference_rows: int
    reference_regions: int
    bootstrap: BootstrapSpec
    level: float


def _number(value: JsonValue, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PublicationCorpusError(f"{field} must be a finite number.")
    return value


def parse_real_protocol(
    protocol: FrozenCorpusProtocol, metric_ids: tuple[str, ...],
) -> RealProtocol:
    """Parse fixed metrics, denominators, and bootstrap controls without overrides."""
    case = protocol.case("paired-full-archive-v1")
    actual_ids = tuple(text(value, "paired metric") for value in array(required(case, "metric_ids", "paired case"), "metric_ids"))
    if actual_ids != metric_ids:
        raise PublicationCorpusError("The paired-full-archive-v1 metric order or membership changed.")
    bootstrap = mapping(required(case, "bootstrap", "paired case"), "paired bootstrap")
    definitions = mapping(required(protocol.payload, "metric_definitions", "protocol"), "metric_definitions")
    thresholds = mapping(required(protocol.payload, "concrete_thresholds", "protocol"), "concrete_thresholds")
    parsed_thresholds: dict[str, int | float] = {}
    directions: dict[str, AcceptanceDirection] = {}
    for metric_id in metric_ids:
        parsed_thresholds[metric_id] = _number(required(thresholds, metric_id, "thresholds"), metric_id)
        definition = mapping(required(definitions, metric_id, "definitions"), metric_id)
        direction = text(required(definition, "acceptance_direction", metric_id), "direction")
        if direction not in ("minimum", "maximum"):
            raise PublicationCorpusError(f"{metric_id} has invalid acceptance direction {direction!r}.")
        directions[metric_id] = direction
    level = float(_number(required(bootstrap, "level", "bootstrap"), "bootstrap.level"))
    bootstrap_spec = BootstrapSpec(
        integer(required(bootstrap, "seed", "bootstrap"), "bootstrap.seed"),
        integer(required(bootstrap, "replicates", "bootstrap"), "bootstrap.replicates"), level,
    )
    return RealProtocol(
        MappingProxyType(parsed_thresholds), MappingProxyType(directions),
        integer(required(case, "reference_fit_records", "paired case"), "reference_fit_records"),
        integer(required(case, "reference_regions", "paired case"), "reference_regions"),
        bootstrap_spec, level,
    )
