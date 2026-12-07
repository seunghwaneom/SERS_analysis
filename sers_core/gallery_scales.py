"""Shared display limits for corresponding stored-result folder plots.

Only replay-only builders participate: deriving limits must not load spectra or
refit a peer folder. Each folder still plots its own observations and statistics.
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from . import plotting

if TYPE_CHECKING:
    from .gallery_rendering import AnalysisGalleryRegistry, GallerySelection


_SHARED_FIGURES = frozenset({
    "voltage-set-mean", "global-fit-voltage-set", "spot-mean-voltage-fit",
    "spot-mean-selection", "component-trajectories", "named-peak-relative-shift",
    "protocol-observables", "shape-summary", "representative-fit-residual",
    "reference-fit-residual", "spot-slope-small-multiples", "spot-mean-slope",
})


def _cohort_key(result, region):
    return (tuple(sorted({str(fit.compound) for fit in region.fits})),
            plotting._result_intensity_units(result))


def _axes(figure):
    for index, axis in enumerate(figure.axes):
        if not axis.axison or not axis.has_data() or axis.get_label() == "<colorbar>" or axis.images:
            continue
        # Physical quantities remain separate; repeated relative panels share
        # one range, so their zero levels also align across folders.
        label = axis.get_gid() or axis.get_ylabel() or f"panel-{index}"
        yield (label, axis.get_yscale()), axis


class SharedGalleryYScales:
    """Lazy, comparison-local limits, invalidated with the published result set."""

    def __init__(self, results):
        from .gallery_rendering import AnalysisGalleryRegistry

        self._registries = tuple(AnalysisGalleryRegistry(result) for result in results)
        entries = [(registry, region) for registry in self._registries
                   for region in registry._regions.values()]
        self._peers = {}
        # Match corresponding spectral windows even when independent discovery
        # gave Au and Ag slightly different bounds. This shares display scales,
        # not component identities. Ambiguous overlapping regions stay separate.
        while entries:
            group = [entries.pop(0)]
            for registry, region in group:
                low, high = region.region.bounds_cm1
                matches = [(peer, other) for peer, other in entries
                           if _cohort_key(peer.result, other) == _cohort_key(registry.result, region)
                           and max(low, other.region.bounds_cm1[0]) < min(high, other.region.bounds_cm1[1])]
                entries = [entry for entry in entries
                           if not any(entry[0] is peer and entry[1] is other for peer, other in matches)]
                group.extend(matches)
            if len({id(registry.result) for registry, _ in group}) != len(group):
                continue
            members = tuple((registry, region.region.region_id) for registry, region in group)
            for registry, region_id in members:
                self._peers[id(registry.result), region_id] = members
        self._limits = {}

    def apply(self, registry: AnalysisGalleryRegistry, selection: GallerySelection, figure):
        name = selection.figure_name or next(iter(dict(
            registry.choices(selection.category, selection.region_id))), None)
        if name not in _SHARED_FIGURES:
            return
        peers = self._peers.get((id(registry.result), selection.region_id), ())
        if len(peers) < 2:
            return
        cache_key = (tuple((id(peer.result), region_id) for peer, region_id in peers),
                     replace(selection, region_id="", figure_name=name))
        if cache_key not in self._limits:
            limits = {}

            def collect(source):
                for key, axis in _axes(source):
                    low, high = sorted(axis.get_ylim())
                    if not np.isfinite([low, high]).all():
                        continue
                    old_low, old_high = limits.get(key, (low, high))
                    limits[key] = (min(low, old_low), max(high, old_high))

            collect(figure)
            for peer, peer_region in peers:
                if peer.result is registry.result:
                    continue
                if name not in dict(peer.choices(selection.category, peer_region)):
                    continue
                if selection.spot_id is not None and selection.spot_id not in peer.spots(peer_region):
                    continue
                peer_figure = peer._build_selection(replace(selection, region_id=peer_region, figure_name=name))
                try:
                    collect(peer_figure)
                finally:
                    peer_figure.clear()
            self._limits[cache_key] = limits
        for key, axis in _axes(figure):
            bounds = self._limits[cache_key].get(key)
            if bounds is not None:
                axis.set_ylim(bounds[::-1] if axis.yaxis_inverted() else bounds)
