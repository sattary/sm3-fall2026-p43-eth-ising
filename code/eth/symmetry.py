"""Symmetry-sector reduction and operator assembly for the 1D mixed-field Ising chain.

Hamiltonian (periodic boundary conditions):
    H = sum_{j=0}^{N-1} (J * sigma_j^z sigma_{j+1}^z + h_x * sigma_j^x + h_z * sigma_j^z)

Convention: computational bit 0 -> |up> (+1), bit 1 -> |down> (-1), matching
sigma^z = diag(+1, -1).
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

_REV8_LUT = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.int32)
_POP8_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _bit_reverse(states: np.ndarray, n_sites: int) -> np.ndarray:
    """Reverse the lowest n_sites bits of each int32 state (valid for n_sites <= 24)."""
    rev = (
        (_REV8_LUT[states & 0xFF] << 16)
        | (_REV8_LUT[(states >> 8) & 0xFF] << 8)
        | _REV8_LUT[(states >> 16) & 0xFF]
    )
    return rev >> (24 - n_sites)


def _popcount(arr: np.ndarray) -> np.ndarray:
    """Count set bits in each int32 entry (valid for 24-bit masks)."""
    return (
        _POP8_LUT[arr & 0xFF]
        + _POP8_LUT[(arr >> 8) & 0xFF]
        + _POP8_LUT[(arr >> 16) & 0xFF]
    )


def build_trivial_sector(
    n_sites: int, use_spin_flip: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (reps, orbit_id, orbit_size) for the (k=0, P=+1[, p_x=+1]) irrep.

    Vectorized orbit minimization avoids Python loops over the 2^N basis and
    guarantees an exact orthonormal basis |a> = M_a^{-1/2} sum_{s in O_a} |s>.
    """
    if not (4 <= n_sites <= 20):
        raise ValueError(f"n_sites must be in [4, 20], got {n_sites}")
    n_states = 1 << n_sites
    mask = n_states - 1
    states = np.arange(n_states, dtype=np.int32)
    rev_states = _bit_reverse(states, n_sites)

    rep = states.copy()
    for shift in range(n_sites):
        rot = ((states << shift) | (states >> (n_sites - shift))) & mask
        np.minimum(rep, rot, out=rep)
        rrot = ((rev_states << shift) | (rev_states >> (n_sites - shift))) & mask
        np.minimum(rep, rrot, out=rep)
        if use_spin_flip:
            np.minimum(rep, rot ^ mask, out=rep)
            np.minimum(rep, rrot ^ mask, out=rep)

    reps, orbit_id, orbit_size = np.unique(
        rep, return_inverse=True, return_counts=True
    )
    return (
        reps.astype(np.int32),
        orbit_id.astype(np.int32),
        orbit_size.astype(np.float64),
    )


def diagonal_observables(
    states: np.ndarray, n_sites: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate per-site (c1, c2, mz) diagonal observables on computational states."""
    mask = (1 << n_sites) - 1
    rot1 = ((states << 1) | (states >> (n_sites - 1))) & mask
    rot2 = ((states << 2) | (states >> (n_sites - 2))) & mask

    inv_n = 1.0 / float(n_sites)
    c1 = (n_sites - 2 * _popcount(states ^ rot1)) * inv_n
    c2 = (n_sites - 2 * _popcount(states ^ rot2)) * inv_n
    mz = (n_sites - 2 * _popcount(states)) * inv_n
    return c1.astype(np.float64), c2.astype(np.float64), mz.astype(np.float64)


def build_sector_operators(
    n_sites: int,
    j_coupling: float,
    hx: float,
    hz: float,
    use_spin_flip: bool,
) -> tuple[np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble dense H and sparse M_x plus diagonal observables in the resolved sector."""
    reps, orbit_id, orbit_size = build_trivial_sector(n_sites, use_spin_flip)
    dim = len(reps)
    c1, c2, mz = diagonal_observables(reps, n_sites)

    sqrt_m = np.sqrt(orbit_size)
    rows = np.empty(dim * n_sites, dtype=np.int32)
    cols = np.empty(dim * n_sites, dtype=np.int32)
    vals = np.empty(dim * n_sites, dtype=np.float64)
    idx = np.arange(dim, dtype=np.int32)

    for site in range(n_sites):
        dst = orbit_id[reps ^ (1 << site)]
        sl = slice(site * dim, (site + 1) * dim)
        rows[sl] = dst
        cols[sl] = idx
        vals[sl] = (sqrt_m / sqrt_m[dst]) / float(n_sites)

    mx_sparse = sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    h_dense = (hx * n_sites) * mx_sparse.toarray()
    h_dense[idx, idx] += n_sites * (j_coupling * c1 + hz * mz)
    return h_dense, mx_sparse, c1, c2, mz


def build_full_operators(
    n_sites: int,
    j_coupling: float,
    hx: float,
    hz: float,
) -> tuple[np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble full 2^N operators (no symmetry reduction) for small-N controls."""
    if n_sites > 12:
        raise ValueError("Full unresolved diagonalization is capped at N <= 12")
    n_states = 1 << n_sites
    states = np.arange(n_states, dtype=np.int32)
    c1, c2, mz = diagonal_observables(states, n_sites)

    rows = np.empty(n_states * n_sites, dtype=np.int32)
    cols = np.empty(n_states * n_sites, dtype=np.int32)
    vals = np.full(n_states * n_sites, 1.0 / n_sites, dtype=np.float64)
    for site in range(n_sites):
        sl = slice(site * n_states, (site + 1) * n_states)
        rows[sl] = states ^ (1 << site)
        cols[sl] = states

    mx_full = sparse.coo_matrix((vals, (rows, cols)), shape=(n_states, n_states)).tocsr()
    h_full = (hx * n_sites) * mx_full.toarray()
    h_full[states, states] += n_sites * (j_coupling * c1 + hz * mz)
    return h_full, mx_full, c1, c2, mz
