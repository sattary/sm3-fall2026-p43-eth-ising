"""Symmetry-resolved exact diagonalization for ETH in the 1D mixed-field Ising chain.

Hamiltonian (periodic boundary conditions):
    H = sum_{j=0}^{N-1} (J * sigma_j^z sigma_{j+1}^z + h_x * sigma_j^x + h_z * sigma_j^z)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import linalg, sparse


def _bit_reverse_array(states: np.ndarray, n_sites: int) -> np.ndarray:
    """Reverse the lowest n_sites bits of each int32 state via a 256-entry LUT."""
    lut = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.int32)
    rev = (
        (lut[states & 0xFF] << 16)
        | (lut[(states >> 8) & 0xFF] << 8)
        | lut[(states >> 16) & 0xFF]
    )
    return rev >> (24 - n_sites)


def build_trivial_sector(
    n_sites: int, use_spin_flip: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (reps, orbit_id, orbit_size) for the (k=0, P=+1[, p_x=+1]) sector."""
    if not (4 <= n_sites <= 20):
        raise ValueError(f"n_sites must be in [4, 20], got {n_sites}")
    n_states = 1 << n_sites
    mask = n_states - 1
    states = np.arange(n_states, dtype=np.int32)
    rev_states = _bit_reverse_array(states, n_sites)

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
    return reps.astype(np.int32), orbit_id.astype(np.int32), orbit_size.astype(np.float64)


def _diagonal_observables(
    reps: np.ndarray, n_sites: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (c1, c2, mz) per site on representative states: <sigma^z_j sigma^z_{j+1}>, etc."""
    mask = (1 << n_sites) - 1
    rot1 = ((reps << 1) | (reps >> (n_sites - 1))) & mask
    rot2 = ((reps << 2) | (reps >> (n_sites - 2))) & mask

    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)

    def popcount(arr: np.ndarray) -> np.ndarray:
        return (
            pop_lut[arr & 0xFF]
            + pop_lut[(arr >> 8) & 0xFF]
            + pop_lut[(arr >> 16) & 0xFF]
        )

    c1 = (n_sites - 2 * popcount(reps ^ rot1)) / float(n_sites)
    c2 = (n_sites - 2 * popcount(reps ^ rot2)) / float(n_sites)
    mz = (n_sites - 2 * popcount(reps)) / float(n_sites)
    return c1.astype(np.float64), c2.astype(np.float64), mz.astype(np.float64)


def build_sector_operators(
    n_sites: int,
    j_coupling: float,
    hx: float,
    hz: float,
    use_spin_flip: bool,
) -> tuple[np.ndarray, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build dense H and sparse M_x plus diagonal observables in the resolved sector."""
    reps, orbit_id, orbit_size = build_trivial_sector(n_sites, use_spin_flip)
    dim = len(reps)
    c1, c2, mz = _diagonal_observables(reps, n_sites)

    sqrt_m = np.sqrt(orbit_size)
    rows = np.empty(dim * n_sites, dtype=np.int32)
    cols = np.empty(dim * n_sites, dtype=np.int32)
    vals = np.empty(dim * n_sites, dtype=np.float64)
    idx = np.arange(dim, dtype=np.int32)

    for site in range(n_sites):
        flipped = reps ^ (1 << site)
        dst = orbit_id[flipped]
        sl = slice(site * dim, (site + 1) * dim)
        rows[sl] = dst
        cols[sl] = idx
        vals[sl] = (sqrt_m / sqrt_m[dst]) / float(n_sites)

    mx_sparse = sparse.coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    h_dense = (hx * n_sites) * mx_sparse.toarray()
    h_dense[idx, idx] += n_sites * (j_coupling * c1 + hz * mz)
    return h_dense, mx_sparse, c1, c2, mz


def level_spacing_ratio(evals: np.ndarray, trim_frac: float = 0.25) -> tuple[float, float, int]:
    """Mean adjacent level-spacing ratio <r> and standard error in the bulk spectrum."""
    n = len(evals)
    lo = int(np.floor(trim_frac * n))
    hi = int(np.ceil((1.0 - trim_frac) * n))
    bulk = evals[lo:hi]
    diffs = np.diff(bulk)
    d0, d1 = diffs[:-1], diffs[1:]
    denom = np.maximum(d0, d1)
    valid = denom > 1e-13
    ratios = np.minimum(d0[valid], d1[valid]) / denom[valid]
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
    # Shift by min(-beta * E) per beta to prevent overflow.
    exponents = -np.outer(betas, evals)
    exponents -= np.max(exponents, axis=1, keepdims=True)
    weights = np.exp(exponents)
    weights /= np.sum(weights, axis=1, keepdims=True)
    e_can = weights @ e_density
    o_can = weights @ obs_diag
    return e_can, o_can


def eth_window_metrics(
    e_density: np.ndarray,
    obs_diag: np.ndarray,
    e_can: np.ndarray,
    o_can: np.ndarray,
    half_width: float = 0.25,
) -> dict[str, float | int]:
    """Compute diagonal ETH fluctuation metrics in |E/N| <= half_width."""
    mask = np.abs(e_density) <= half_width
    e_win = e_density[mask]
    o_win = obs_diag[mask]
    order = np.argsort(e_can)
    o_th = np.interp(e_win, e_can[order], o_can[order])
    resid = o_win - o_th
    adj = np.abs(np.diff(o_win))

    mc_mask = np.abs(e_density) <= 0.05
    if np.sum(mc_mask) < 5:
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


def off_diagonal_metrics(
    evals: np.ndarray,
    evecs: np.ndarray,
    mx_sparse: sparse.csr_matrix,
    n_sites: int,
    max_states: int = 200,
) -> dict[str, float | int]:
    """Check off-diagonal M_x elements in a central block around E/N = 0."""
    dim = len(evals)
    k = min(max_states, max(8, dim // 2))
    center = int(np.argmin(np.abs(evals)))
    lo = max(0, center - k // 2)
    hi = min(dim, lo + k)
    lo = max(0, hi - k)
    v_sub = evecs[:, lo:hi]
    mat = v_sub.T @ (mx_sparse @ v_sub)
    off = mat[~np.eye(mat.shape[0], dtype=bool)]
    mean_abs = float(np.mean(np.abs(off)))
    rms = float(np.sqrt(np.mean(off**2)))
    gauss_ratio = float(np.mean(off**2) / (mean_abs**2)) if mean_abs > 0 else float("nan")
    return {
        "n_off_states": int(hi - lo),
        "off_rms": rms,
        "off_gauss_ratio": gauss_ratio,
        "off_de_window": float((evals[hi - 1] - evals[lo]) / float(n_sites)),
    }


def run_unresolved_control(
    n_sites: int, j_coupling: float, hx: float, hz: float
) -> dict[str, object]:
    """Diagonalize the full 2^N Hilbert space (no symmetry reduction) for small N."""
    if n_sites > 12:
        raise ValueError("Unresolved full diagonalization is capped at N <= 12")
    n_states = 1 << n_sites
    states = np.arange(n_states, dtype=np.int32)
    c1, c2, mz = _diagonal_observables(states, n_sites)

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
    evals, evecs = linalg.eigh(h_full, overwrite_a=True)

    mx_diag = np.einsum("ij,ij->j", evecs, mx_full @ evecs)
    c2_diag = c2 @ (evecs**2)
    betas = np.linspace(-3.5, 3.5, 401)
    e_can, mx_can = canonical_curve(evals, mx_diag, n_sites, betas)
    _, c2_can = canonical_curve(evals, c2_diag, n_sites, betas)
    r_mean, r_se, r_count = level_spacing_ratio(evals)
    return {
        "n_sites": n_sites,
        "dim": n_states,
        "r_mean": r_mean,
        "r_se": r_se,
        "r_count": r_count,
        "betas": betas,
        "e_can": e_can,
        "mx_can": mx_can,
        "c2_can": c2_can,
    }


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_case(
    n_sites: int,
    j_coupling: float,
    hx: float,
    hz: float,
    out_dir: Path,
    force: bool = False,
) -> dict[str, object]:
    """Run one (N, h_z) symmetry-resolved diagonalization and save results atomically."""
    regime = "integrable" if abs(hz) < 1e-12 else "chaotic"
    tag = f"N{n_sites:02d}_{regime}"
    npz_path = out_dir / f"{tag}.npz"
    meta_path = out_dir / f"{tag}.json"
    if not force and npz_path.exists() and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    use_spin_flip = regime == "integrable"
    h_dense, mx_sparse, c1, c2, mz = build_sector_operators(
        n_sites, j_coupling, hx, hz, use_spin_flip
    )
    dim = h_dense.shape[0]
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    evals, evecs = linalg.eigh(h_dense, overwrite_a=True)
    t_diag = time.perf_counter() - t1

    e_density = evals / float(n_sites)
    mx_diag = np.einsum("ij,ij->j", evecs, mx_sparse @ evecs)
    v_sq = evecs**2
    c1_diag = c1 @ v_sq
    c2_diag = c2 @ v_sq
    mz_diag = mz @ v_sq

    betas = np.linspace(-3.5, 3.5, 401)
    e_can, mx_can = canonical_curve(evals, mx_diag, n_sites, betas)
    _, c2_can = canonical_curve(evals, c2_diag, n_sites, betas)

    r_mean, r_se, r_count = level_spacing_ratio(evals)
    mx_metrics = eth_window_metrics(e_density, mx_diag, e_can, mx_can)
    c2_metrics = eth_window_metrics(e_density, c2_diag, e_can, c2_can)
    off_metrics = off_diagonal_metrics(evals, evecs, mx_sparse, n_sites)

    _atomic_savez(
        npz_path,
        evals=evals,
        e_density=e_density,
        mx_diag=mx_diag,
        c1_diag=c1_diag,
        c2_diag=c2_diag,
        mz_diag=mz_diag,
        betas=betas,
        e_can=e_can,
        mx_can=mx_can,
        c2_can=c2_can,
    )

    meta: dict[str, object] = {
        "n_sites": n_sites,
        "regime": regime,
        "sector": "k=0, P=+1, p_x=+1" if use_spin_flip else "k=0, P=+1",
        "dim": dim,
        "J": j_coupling,
        "hx": hx,
        "hz": hz,
        "r_mean": r_mean,
        "r_se": r_se,
        "r_count": r_count,
        "mx": mx_metrics,
        "c2": c2_metrics,
        "off_mx": off_metrics,
        "build_sec": round(t_build, 3),
        "diag_sec": round(t_diag, 3),
    }
    _atomic_write_json(meta_path, meta)
    print(
        f"[{tag}] D={dim:5d} <r>={r_mean:.4f}+/-{r_se:.4f} "
        f"rms(mx)={mx_metrics['rms_can']:.5f} rms(c2)={c2_metrics['rms_can']:.5f} "
        f"t_build={t_build:.2f}s t_diag={t_diag:.2f}s",
        flush=True,
    )
    return meta


def self_check() -> None:
    """Verify symmetry-resolved eigenvalues and single-site matrix elements against brute force."""
    n_sites = 8
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sz = np.array([[1.0, 0.0], [0.0, -1.0]])
    eye2 = np.eye(2)

    def site_op(op: np.ndarray, j: int) -> np.ndarray:
        mats = [eye2] * n_sites
        mats[n_sites - 1 - j] = op  # bit j corresponds to 1 << j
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
        # Verify exact symmetry of H_sec and M_x
        assert np.allclose(h_sec, h_sec.T, atol=1e-13)
        mx_dense = mx_sec.toarray()
        assert np.allclose(mx_dense, mx_dense.T, atol=1e-13)

        # Build explicit orthonormal projector P_sec from orbit basis
        reps, orbit_id, orbit_size = build_trivial_sector(n_sites, use_flip)
        dim = len(reps)
        proj = np.zeros((1 << n_sites, dim), dtype=np.float64)
        for s in range(1 << n_sites):
            a = orbit_id[s]
            proj[s, a] = 1.0 / np.sqrt(orbit_size[a])
        assert np.allclose(proj.T @ proj, np.eye(dim), atol=1e-13)
        assert np.allclose(proj.T @ h_full @ proj, h_sec, atol=1e-12)

        evals_s, evecs_s = linalg.eigh(h_sec)
        psi_full = proj @ evecs_s
        # Check single-site <sigma_0^x> matches orbit-averaged M_x
        mx_fast = np.einsum("ij,ij->j", evecs_s, mx_sec @ evecs_s)
        mx_exact = np.einsum("ij,ij->j", psi_full, o_sx0 @ psi_full)
        assert np.allclose(mx_fast, mx_exact, atol=1e-12)

        c2_fast = c2_vec @ (evecs_s**2)
        c2_exact = np.einsum("ij,ij->j", psi_full, o_c20 @ psi_full)
        assert np.allclose(c2_fast, c2_exact, atol=1e-12)

    # Check exact Jordan-Wigner ground-state energy for N=8 TFIM (J=1, hx=0.9045, hz=0)
    # In the even-fermion (p_x = +1) sector, momenta are half-integer: k = (2m+1)*pi/N.
    ks = (2 * np.arange(n_sites) + 1) * np.pi / n_sites
    e0_jw = -np.sum(np.sqrt(1.0 + 0.9045**2 + 2.0 * 0.9045 * np.cos(ks)))
    h_tfim, *_ = build_sector_operators(n_sites, 1.0, 0.9045, 0.0, True)
    e0_ed = float(linalg.eigvalsh(h_tfim)[0])
    assert abs(e0_ed - e0_jw) < 1e-12, f"JW mismatch: {e0_ed} vs {e0_jw}"
    print(f"self_check passed (N=8 brute-force + Jordan-Wigner E0={e0_jw:.10f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Symmetry-resolved ED for 1D MFIM ETH.")
    parser.add_argument("--self-check", action="store_true", help="Run exact N=8 checks.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hx", type=float, default=0.9045)
    parser.add_argument("--hz-list", type=float, nargs="+", default=[0.0, 0.8090])
    parser.add_argument("--unresolved", type=int, nargs="*", default=[8, 10, 12])
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        self_check()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"cases": [], "unresolved": []}

    for n_sites in args.sizes:
        for hz in args.hz_list:
            meta = run_case(n_sites, args.J, args.hx, hz, args.out_dir, force=args.force)
            summary["cases"].append(meta)

    for n_sites in args.unresolved:
        for hz in args.hz_list:
            regime = "integrable" if abs(hz) < 1e-12 else "chaotic"
            tag = f"N{n_sites:02d}_{regime}_unresolved"
            meta_path = args.out_dir / f"{tag}.json"
            npz_path = args.out_dir / f"{tag}.npz"
            if not args.force and meta_path.exists() and npz_path.exists():
                summary["unresolved"].append(json.loads(meta_path.read_text(encoding="utf-8")))
                continue
            t0 = time.perf_counter()
            res = run_unresolved_control(n_sites, args.J, args.hx, hz)
            dt = time.perf_counter() - t0
            _atomic_savez(
                npz_path,
                betas=res["betas"],
                e_can=res["e_can"],
                mx_can=res["mx_can"],
                c2_can=res["c2_can"],
            )
            u_meta = {
                "n_sites": n_sites,
                "regime": regime,
                "dim": res["dim"],
                "r_mean": res["r_mean"],
                "r_se": res["r_se"],
                "r_count": res["r_count"],
                "elapsed_sec": round(dt, 3),
            }
            _atomic_write_json(meta_path, u_meta)
            summary["unresolved"].append(u_meta)
            print(
                f"[{tag}] D={res['dim']:5d} <r>={res['r_mean']:.4f}+/-{res['r_se']:.4f} "
                f"t={dt:.2f}s",
                flush=True,
            )

    _atomic_write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
