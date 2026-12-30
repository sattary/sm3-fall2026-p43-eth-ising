"""Pure spectral and eigenstate-thermalization diagnostics."""

from __future__ import annotations

import numpy as np
from scipy import sparse

R_GOE: float = 0.5307
R_POISSON: float = float(2.0 * np.log(2.0) - 1.0)


def goe_surmise(r: np.ndarray) -> np.ndarray:
    """Atas et al. (PRL 110, 084101) Wigner-like surmise P_GOE(r) on r in [0, 1]."""
    return (27.0 / 4.0) * (r + r**2) / np.power(1.0 + r + r**2, 2.5)


def poisson_surmise(r: np.ndarray) -> np.ndarray:
    """Exact Poisson spacing-ratio density P_Poisson(r) = 2 / (1 + r)^2 on [0, 1]."""
    return 2.0 / np.power(1.0 + r, 2)


def level_spacing_ratios(evals: np.ndarray, trim_frac: float = 0.25) -> np.ndarray:
    """Return consecutive spacing ratios r_n in the bulk [trim_frac, 1 - trim_frac]."""
    n = len(evals)
    lo = int(np.floor(trim_frac * n))
    hi = int(np.ceil((1.0 - trim_frac) * n))
    diffs = np.diff(evals[lo:hi])
    d0, d1 = diffs[:-1], diffs[1:]
    denom = np.maximum(d0, d1)
    valid = denom > 1e-13
    return np.minimum(d0[valid], d1[valid]) / denom[valid]


def level_spacing_stats(
    evals: np.ndarray, trim_frac: float = 0.25
) -> tuple[float, float, int]:
    """Return (mean <r>, standard error, sample count) in the bulk spectrum."""
    ratios = level_spacing_ratios(evals, trim_frac=trim_frac)
    mean_r = float(np.mean(ratios))
    se_r = float(np.std(ratios, ddof=1) / np.sqrt(len(ratios)))
    return mean_r, se_r, int(len(ratios))


def canonical_curve(
    evals: np.ndarray,
    obs_diag: np.ndarray,
    n_sites: int,
    betas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate canonical thermal energy density e(beta) and <O>_can(beta)."""
    e_density = evals / float(n_sites)
    # Row-wise max shift prevents exp overflow across positive and negative betas.
    exponents = -np.outer(betas, evals)
    exponents -= np.max(exponents, axis=1, keepdims=True)
    weights = np.exp(exponents)
    weights /= np.sum(weights, axis=1, keepdims=True)
    return weights @ e_density, weights @ obs_diag


def eth_window_metrics(
    e_density: np.ndarray,
    obs_diag: np.ndarray,
    e_can: np.ndarray,
    o_can: np.ndarray,
    half_width: float = 0.25,
) -> dict[str, float | int]:
    """Compute diagonal ETH fluctuation metrics in |E/(NJ)| <= half_width."""
    mask = np.abs(e_density) <= half_width
    e_win = e_density[mask]
    o_win = obs_diag[mask]
    order = np.argsort(e_can)
    o_th = np.interp(e_win, e_can[order], o_can[order])
    resid = o_win - o_th
    adj = np.abs(np.diff(o_win))

    mc_mask = np.abs(e_density) <= 0.05
    if int(np.sum(mc_mask)) < 5:
        closest = np.argsort(np.abs(e_density))[: min(10, len(e_density))]
        o_mc = float(np.mean(obs_diag[closest]))
    else:
        o_mc = float(np.mean(obs_diag[mc_mask]))
    o_can_zero = float(np.interp(0.0, e_can[order], o_can[order]))

    return {
        "n_window": int(len(o_win)),
        "rms_can": float(np.sqrt(np.mean(resid**2))),
        "mean_adj": float(np.mean(adj)) if len(adj) > 0 else float("nan"),
        "max_can": float(np.max(np.abs(resid))),
        "o_mc_zero": o_mc,
        "o_can_zero": o_can_zero,
        "mc_can_diff": float(abs(o_mc - o_can_zero)),
    }


def offdiag_block(
    evals: np.ndarray,
    evecs: np.ndarray,
    mx_sparse: sparse.csr_matrix,
    k_states: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Return central k-state energies and exact sigma_1^x matrix in that eigenbasis."""
    dim = len(evals)
    k = min(int(k_states), dim)
    center = int(np.argmin(np.abs(evals)))
    lo = max(0, center - k // 2)
    hi = min(dim, lo + k)
    lo = max(0, hi - k)

    v_sub = evecs[:, lo:hi]
    mat = v_sub.T @ (mx_sparse @ v_sub)
    return evals[lo:hi].copy(), mat


def offdiag_spectral_pairs(
    evals: np.ndarray,
    evecs: np.ndarray,
    mx_sparse: sparse.csr_matrix,
    k_center: int = 100,
    dtype: np.dtype = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (omega, vals) for unique off-diagonal pairs with one central state."""
    dim = len(evals)
    k = min(int(k_center), dim)
    center = int(np.argmin(np.abs(evals)))
    lo = max(0, center - k // 2)
    hi = min(dim, lo + k)
    lo = max(0, hi - k)
    center_idx = np.arange(lo, hi, dtype=np.int64)

    m_rect = evecs[:, lo:hi].T @ (mx_sparse @ evecs)
    a_glob = np.repeat(center_idx, dim)
    b_glob = np.tile(np.arange(dim, dtype=np.int64), k)
    omega = np.abs(evals[b_glob] - evals[a_glob])
    in_center = (b_glob >= lo) & (b_glob < hi)
    keep = (a_glob != b_glob) & (omega > 0.0)
    keep &= (~in_center) | (b_glob > a_glob)
    return omega[keep].astype(dtype), m_rect.ravel()[keep].astype(dtype)


def off_diagonal_metrics(
    evals: np.ndarray,
    evecs: np.ndarray,
    mx_sparse: sparse.csr_matrix,
    n_sites: int,
    max_states: int = 200,
) -> dict[str, float | int]:
    """Evaluate off-diagonal M_x RMS and Gaussian ratio <O^2>/<|O|>^2 near E/N = 0."""
    dim = len(evals)
    k = min(max_states, max(8, dim // 2))
    e_sub, mat = offdiag_block(evals, evecs, mx_sparse, k_states=k)
    off = mat[~np.eye(mat.shape[0], dtype=bool)]
    mean_abs = float(np.mean(np.abs(off)))
    rms = float(np.sqrt(np.mean(off**2)))
    gauss_ratio = float(np.mean(off**2) / (mean_abs**2)) if mean_abs > 0 else float("nan")
    return {
        "n_off_states": int(len(e_sub)),
        "off_rms": rms,
        "off_gauss_ratio": gauss_ratio,
        "off_de_window": float((e_sub[-1] - e_sub[0]) / float(n_sites)),
    }
