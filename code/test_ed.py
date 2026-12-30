"""Exact verification checks for symmetry reduction, observables, and RMT surmises."""

from __future__ import annotations

import numpy as np
from scipy import integrate, linalg

from eth.diagnostics import (
    R_POISSON,
    goe_surmise,
    off_diagonal_metrics,
    offdiag_block,
    offdiag_spectral_pairs,
    poisson_surmise,
)
from eth.symmetry import build_sector_operators, build_trivial_sector


def test_symmetry_sector_against_kronecker() -> None:
    """Verify sector H and single-site diagonal matrix elements match 2^8 Kronecker ED."""
    n_sites = 8
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye2 = np.eye(2)

    def site_op(op: np.ndarray, j: int) -> np.ndarray:
        mats = [eye2] * n_sites
        mats[n_sites - 1 - j] = op
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    sx_list = [site_op(sx, j) for j in range(n_sites)]
    sz_list = [site_op(sz, j) for j in range(n_sites)]
    o_sx0 = sx_list[0]
    o_c20 = sz_list[0] @ sz_list[2]

    for hz, use_flip in [(0.8090, False), (0.0, True)]:
        h_full = sum(
            sz_list[j] @ sz_list[(j + 1) % n_sites] + 0.9045 * sx_list[j] + hz * sz_list[j]
            for j in range(n_sites)
        )
        h_sec, mx_sec, _, c2_vec, _ = build_sector_operators(n_sites, 1.0, 0.9045, hz, use_flip)
        assert np.allclose(h_sec, h_sec.T, atol=1e-13)
        mx_dense = mx_sec.toarray()
        assert np.allclose(mx_dense, mx_dense.T, atol=1e-13)

        reps, orbit_id, orbit_size = build_trivial_sector(n_sites, use_flip)
        proj = np.zeros((1 << n_sites, len(reps)), dtype=np.float64)
        for s in range(1 << n_sites):
            a = orbit_id[s]
            proj[s, a] = 1.0 / np.sqrt(orbit_size[a])
        assert np.allclose(proj.T @ proj, np.eye(len(reps)), atol=1e-13)
        assert np.allclose(proj.T @ h_full @ proj, h_sec, atol=1e-12)

        _, evecs_s = linalg.eigh(h_sec)
        psi_full = proj @ evecs_s
        mx_fast = np.einsum("ij,ij->j", evecs_s, mx_sec @ evecs_s)
        mx_exact = np.einsum("ij,ij->j", psi_full, o_sx0 @ psi_full)
        assert np.allclose(mx_fast, mx_exact, atol=1e-12)

        c2_fast = c2_vec @ (evecs_s**2)
        c2_exact = np.einsum("ij,ij->j", psi_full, o_c20 @ psi_full)
        assert np.allclose(c2_fast, c2_exact, atol=1e-12)


def test_jordan_wigner_ground_state() -> None:
    """Verify N=8 integrable TFIM ground-state energy against exact free-fermion sum."""
    n_sites = 8
    ks = (2 * np.arange(n_sites) + 1) * np.pi / n_sites
    e0_jw = float(-np.sum(np.sqrt(1.0 + 0.9045**2 + 2.0 * 0.9045 * np.cos(ks))))
    h_tfim, *_ = build_sector_operators(n_sites, 1.0, 0.9045, 0.0, True)
    e0_ed = float(linalg.eigvalsh(h_tfim)[0])
    assert abs(e0_ed - e0_jw) < 1e-12, f"JW mismatch: {e0_ed} vs {e0_jw}"


def test_rmt_surmise_normalization() -> None:
    """Verify P_GOE(r) and P_Poisson(r) integrate to 1 on [0, 1]."""
    norm_goe, _ = integrate.quad(goe_surmise, 0.0, 1.0)
    norm_poi, _ = integrate.quad(poisson_surmise, 0.0, 1.0)
    mean_poi, _ = integrate.quad(lambda r: r * poisson_surmise(r), 0.0, 1.0)
    assert abs(norm_goe - 1.0) < 1e-12
    assert abs(norm_poi - 1.0) < 1e-12
    assert abs(mean_poi - R_POISSON) < 1e-12


def test_offdiag_block_symmetry_and_metrics() -> None:
    """Verify central off-diagonal block symmetry and agreement with off_diagonal_metrics."""
    n_sites = 8
    h_dense, mx_sparse, *_ = build_sector_operators(n_sites, 1.0, 0.9045, 0.8090, False)
    evals, evecs = linalg.eigh(h_dense, overwrite_a=True)
    dim = len(evals)
    k = min(200, max(8, dim // 2))
    e_sub, mat = offdiag_block(evals, evecs, mx_sparse, k_states=k)
    assert len(e_sub) == k
    assert mat.shape == (k, k)
    assert np.max(np.abs(mat - mat.T)) < 1e-12

    metrics = off_diagonal_metrics(evals, evecs, mx_sparse, n_sites, max_states=200)
    off = mat[~np.eye(k, dtype=bool)]
    rms = float(np.sqrt(np.mean(off**2)))
    mean_abs = float(np.mean(np.abs(off)))
    gauss_ratio = float(np.mean(off**2) / (mean_abs**2))
    assert metrics["n_off_states"] == len(e_sub)
    assert abs(float(metrics["off_rms"]) - rms) < 1e-12
    assert abs(float(metrics["off_gauss_ratio"]) - gauss_ratio) < 1e-9


def test_offdiag_spectral_pairs_against_direct() -> None:
    """Verify full-bandwidth off-diagonal pairs against direct matrix multiplication."""
    n_sites = 8
    h_dense, mx_sparse, *_ = build_sector_operators(n_sites, 1.0, 0.9045, 0.8090, False)
    evals, evecs = linalg.eigh(h_dense, overwrite_a=True)
    k_center = 20
    omega, vals = offdiag_spectral_pairs(
        evals, evecs, mx_sparse, k_center=k_center, dtype=np.float64
    )

    dim = len(evals)
    center = int(np.argmin(np.abs(evals)))
    lo = max(0, center - k_center // 2)
    hi = min(dim, lo + k_center)
    lo = max(0, hi - k_center)
    direct = (evecs.T @ (mx_sparse @ evecs))[lo:hi, :]

    expected_omega: list[float] = []
    expected_vals: list[float] = []
    for i in range(lo, hi):
        for j in range(dim):
            if i == j:
                continue
            if lo <= j < hi and j <= i:
                continue
            dw = abs(float(evals[j] - evals[i]))
            if dw <= 0.0:
                continue
            expected_omega.append(dw)
            expected_vals.append(float(direct[i - lo, j]))
    eo = np.asarray(expected_omega)
    ev = np.asarray(expected_vals)
    assert len(omega) == len(eo)
    assert np.max(np.abs(omega - eo)) < 1e-12
    assert np.max(np.abs(vals - ev)) < 1e-12

    omega32, vals32 = offdiag_spectral_pairs(evals, evecs, mx_sparse, k_center=k_center)
    assert omega32.dtype == np.float32 and vals32.dtype == np.float32
    assert np.allclose(omega32, eo.astype(np.float32), atol=1e-6)
    assert np.allclose(vals32, ev.astype(np.float32), atol=1e-6)


if __name__ == "__main__":
    test_symmetry_sector_against_kronecker()
    test_jordan_wigner_ground_state()
    test_rmt_surmise_normalization()
    test_offdiag_block_symmetry_and_metrics()
    test_offdiag_spectral_pairs_against_direct()
    print("all verification checks passed")
