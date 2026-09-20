"""Bounded process-local storage for completed CPA numerical evidence."""
from __future__ import annotations

from threading import Lock
from typing import assert_never

from ._cpa_cache_execution import cc_execution_spec
from ._cpa_cache_execution import cn_execution_spec
from ._cpa_cache_identity import cc_unit_identity
from ._cpa_cache_identity import cn_unit_identity
from ._cpa_cache_revision import snapshot_numerical_revision
from .cpa_batch_evidence import (
    CPAUnitIdentity,
    CompletedCPAUnit,
    decode_cc_result,
    decode_cn_result,
)


def _target_selection(target_ids: tuple[str, ...]) -> tuple[str, ...]:
    targets = tuple(target_ids)
    if any(not isinstance(target, str) or not target.strip() for target in targets):
        raise ValueError("CPA cache target selection must contain only nonblank strings.")
    if len(set(targets)) != len(targets):
        raise ValueError("CPA cache target selection cannot contain duplicates.")
    return targets


def _is_reusable(unit: CompletedCPAUnit) -> bool:
    match unit.identity.kind:
        case "cc_record":
            return decode_cc_result(unit.evidence_json).status != "failed"
        case "cn_resolved_group":
            result = decode_cn_result(unit.evidence_json)
            fits = result.region_results[0].fits
            return (
                len(result.records) == len(unit.identity.target_ids)
                and len(fits) == len(unit.identity.target_ids)
                and all(fit.success for fit in fits)
            )
        case unreachable:
            assert_never(unreachable)


class CPANumericalCache:
    """Store the latest immutable CC slots and one complete CN cohort slot."""

    def __init__(self, target_ids: tuple[str, ...]) -> None:
        self._target_ids = _target_selection(target_ids)
        self._cc_units: dict[str, CompletedCPAUnit] = {}
        self._cn_unit: CompletedCPAUnit | None = None
        self._epoch = 0
        self._lock = Lock()

    @property
    def epoch(self) -> int:
        """Return the token workers must capture before numerical work."""
        with self._lock:
            return self._epoch

    @property
    def count(self) -> int:
        """Return the number of occupied logical storage slots."""
        with self._lock:
            return len(self._cc_units) + int(self._cn_unit is not None)

    def __len__(self) -> int:
        return self.count

    def lookup(self, identity: CPAUnitIdentity) -> CompletedCPAUnit | None:
        """Return evidence only for an exact identity in the current cohort."""
        with self._lock:
            match identity.kind:
                case "cc_record":
                    unit = self._cc_units.get(identity.target_ids[0])
                case "cn_resolved_group":
                    unit = self._cn_unit
                case unreachable:
                    assert_never(unreachable)
            if unit is None or unit.identity != identity:
                return None
            return unit

    def remember(
        self,
        unit: CompletedCPAUnit,
        *,
        epoch: int | None = None,
    ) -> bool:
        """Store complete evidence unless its cohort or worker epoch is retired."""
        if type(unit) is not CompletedCPAUnit or not _is_reusable(unit):
            return False
        with self._lock:
            if epoch is not None and epoch != self._epoch:
                return False
            match unit.identity.kind:
                case "cc_record":
                    target_id = unit.identity.target_ids[0]
                    if target_id not in self._target_ids:
                        return False
                    self._cc_units[target_id] = unit
                case "cn_resolved_group":
                    if unit.identity.target_ids != self._target_ids:
                        return False
                    self._cn_unit = unit
                case unreachable:
                    assert_never(unreachable)
            return True

    def prune(self, target_ids: tuple[str, ...]) -> None:
        """Replace the ordered cohort and retire storage that no longer matches."""
        targets = _target_selection(target_ids)
        retained = set(targets)
        with self._lock:
            self._target_ids = targets
            self._cc_units = {
                target_id: unit
                for target_id, unit in self._cc_units.items()
                if target_id in retained
            }
            if self._cn_unit is not None and self._cn_unit.identity.target_ids != targets:
                self._cn_unit = None
            self._epoch += 1

    def clear(self) -> None:
        """Retire all stored units and workers while retaining the selected cohort."""
        with self._lock:
            self._cc_units.clear()
            self._cn_unit = None
            self._epoch += 1
