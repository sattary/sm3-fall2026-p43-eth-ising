"""Symmetry-resolved exact diagonalization and ETH diagnostics for 1D spin chains."""

from .diagnostics import (
    R_GOE,
    R_POISSON,
    canonical_curve,
    eth_window_metrics,
    goe_surmise,
    level_spacing_ratios,
    level_spacing_stats,
    off_diagonal_metrics,
    poisson_surmise,
)
from .symmetry import (
    build_full_operators,
    build_sector_operators,
    build_trivial_sector,
    diagonal_observables,
)

__all__ = [
    "R_GOE",
    "R_POISSON",
    "build_full_operators",
    "build_sector_operators",
    "build_trivial_sector",
    "canonical_curve",
    "diagonal_observables",
    "eth_window_metrics",
    "goe_surmise",
    "level_spacing_ratios",
    "level_spacing_stats",
    "off_diagonal_metrics",
    "poisson_surmise",
]
