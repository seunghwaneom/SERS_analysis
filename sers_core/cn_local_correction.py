"""Compatibility imports for the stable CN local-wavenumber module."""
from .cn_local_wavenumber import (
    METHODS, PROTOCOL, CNLocalSelection, build_cn_local_figure, cn_local_csv,
    cn_peak_options, compute_cn_local_correction,
)

__all__ = [
    "METHODS", "PROTOCOL", "CNLocalSelection", "build_cn_local_figure",
    "cn_local_csv", "cn_peak_options", "compute_cn_local_correction",
]
