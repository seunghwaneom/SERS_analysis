"""Frozen physical-spot cluster bootstrap for paired improvements."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .nir_publication_real_types import ContentSha256, OriginalComparator, PhysicalSpotId


@dataclass(frozen=True, slots=True)
class PairedValue:
    original: float
    candidate: float


@dataclass(frozen=True, slots=True)
class BootstrapSpec:
    seed: int
    replicates: int
    level: float


def relative_median_improvement(
    original: NDArray[np.float64], candidate: NDArray[np.float64],
) -> float | None:
    """Return median relative reduction when its reference scale is defined."""
    baseline = float(np.median(original))
    if baseline <= 0.0:
        return None
    return (baseline - float(np.median(candidate))) / baseline


def cluster_membership(
    originals: tuple[OriginalComparator, ...],
) -> tuple[tuple[int, ...], ...]:
    """Nest repeats by spot and link exact-content copies without merging rows."""
    parents = list(range(len(originals)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = root(left), root(right)
        if left_root != right_root:
            parents[right_root] = left_root

    spots: dict[PhysicalSpotId, int] = {}
    copies: dict[ContentSha256, int] = {}
    for index, row in enumerate(originals):
        union(index, spots.setdefault(row.physical_spot_id, index))
        union(index, copies.setdefault(row.content_sha256, index))
    members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(originals)):
        members[root(index)].append(index)
    return tuple(tuple(indices) for _, indices in sorted(members.items()))


def bootstrap_lower_bound(
    values: tuple[PairedValue, ...],
    clusters: tuple[tuple[int, ...], ...],
    spec: BootstrapSpec,
) -> float | None:
    """Return the two-sided interval lower bound without inventing zero effects."""
    if not values or not clusters:
        return None
    rng = np.random.Generator(np.random.PCG64(spec.seed))
    samples = np.empty(spec.replicates, dtype=np.float64)
    for replicate in range(spec.replicates):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        indices = tuple(index for cluster in sampled for index in clusters[int(cluster)])
        improvement = relative_median_improvement(
            np.asarray([values[index].original for index in indices]),
            np.asarray([values[index].candidate for index in indices]),
        )
        if improvement is None:
            return None
        samples[replicate] = improvement
    return float(np.quantile(samples, (1.0 - spec.level) / 2.0))
