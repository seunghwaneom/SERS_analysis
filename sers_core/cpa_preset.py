"""P0 CPA preset: canonical range constants and the preset container.

This module owns the three-range vocabulary (display / search / fit) for the P0
CPA batch.  It does not duplicate CPABandSettings or AcquisitionProfile
validation; it binds externally visible ROI boundaries to one existing
``CPABandSettings`` snapshot. The fingerprint covers every fit-affecting CPA
setting plus the staged CN search range.

Three ranges are intentionally kept separate so that the UI can express
observation / display changes without triggering any model refit:

  display_range_cm1  — observation window for rendering spectra (1700–2400).
                       Changes here NEVER alter the quantitative fingerprint.

  cc_fit_range_cm1   — CC band initial fit ROI (default 1930–2100).  Any
                       change alters the fingerprint and invalidates results.

  cn_search_range_cm1 — CN staged-path proposal range (default 2190–2260).
                       CN computation is always gated by an explicit approval;
                       any range change alters the fingerprint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .cpa_band import CPABandSettings
from .types import canonical_sha256


# ---------------------------------------------------------------------------
# Canonical P0 CPA range defaults
# ---------------------------------------------------------------------------

#: CC band initial fit ROI; matches CPABandSettings.bounds_cm1 default.
CPA_P0_CC_FIT_RANGE_CM1: tuple[float, float] = (1930.0, 2100.0)

#: CC review bounds: the fit ROI may be adjusted within this wider window.
CPA_P0_CC_REVIEW_RANGE_CM1: tuple[float, float] = (1900.0, 2120.0)

#: CN staged proposal search range; requires explicit approval before fitting.
CPA_P0_CN_SEARCH_RANGE_CM1: tuple[float, float] = (2190.0, 2260.0)

#: Observation / display window; kept separate from all fit and search ranges.
CPA_P0_DISPLAY_RANGE_CM1: tuple[float, float] = (1700.0, 2400.0)


# ---------------------------------------------------------------------------
# P0CPAPreset dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class P0CPAPreset:
    """Immutable P0 CPA batch preset.

    Holds the three ROI types used in the P0 batch workflow:
    - ``display_range_cm1``: observation window only; changes here never cause
      a refit and are excluded from the quantitative fingerprint.
    - ``cc_fit_range_cm1``: CC band fit ROI; feeds CPABandSettings.bounds_cm1.
    - ``cn_search_range_cm1``: CN staged-path proposal range.

    ``quantitative_fingerprint()`` covers the complete existing CPA settings
    snapshot and the staged CN range, so display-only changes do not invalidate
    numerical evidence while every engine-setting change does.
    """

    display_range_cm1: tuple[float, float] = CPA_P0_DISPLAY_RANGE_CM1
    cc_fit_range_cm1: tuple[float, float] = CPA_P0_CC_FIT_RANGE_CM1
    cn_search_range_cm1: tuple[float, float] = CPA_P0_CN_SEARCH_RANGE_CM1
    settings: CPABandSettings = field(default_factory=CPABandSettings)

    def __post_init__(self) -> None:
        for name in ("display_range_cm1", "cn_search_range_cm1"):
            bounds = tuple(float(value) for value in getattr(self, name))
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError(f"{name} must be a finite increasing pair.")
            object.__setattr__(self, name, bounds)
        if not isinstance(self.settings, CPABandSettings):
            raise TypeError("settings must be CPABandSettings.")
        cc_bounds = tuple(float(value) for value in self.cc_fit_range_cm1)
        if self.settings.bounds_cm1 != cc_bounds:
            object.__setattr__(self, "settings", replace(self.settings, bounds_cm1=cc_bounds))
        object.__setattr__(self, "cc_fit_range_cm1", cc_bounds)

    @property
    def cc_settings(self) -> CPABandSettings:
        """The existing CPA engine settings snapshot used by this preset."""
        return self.settings

    @property
    def cn_staged(self) -> bool:
        """Presentation hint only; execution still requires a resolved staged-plan binding."""
        return True

    def quantitative_settings(self) -> dict[str, object]:
        """Return every fit-affecting setting; display-only state is deliberately absent."""
        return {
            "cc": asdict(self.settings),
            "cn_search_range_cm1": list(self.cn_search_range_cm1),
            "cc_input": "native_raw_counts",
            "cc_background": "joint_centered_polynomial",
            "cn_execution": "resolved_staged_analysis_plan",
        }

    def quantitative_fingerprint(self) -> str:
        """SHA-256 of the complete quantitative engine settings snapshot."""
        return canonical_sha256(self.quantitative_settings())

    def is_display_only_change(self, other: "P0CPAPreset") -> bool:
        """True when self and other differ only in display_range_cm1.

        Returns False when the objects are identical (no change at all) or when
        any quantitative range also differs.
        """
        return (
            self.quantitative_fingerprint() == other.quantitative_fingerprint()
            and self.display_range_cm1 != other.display_range_cm1
        )
