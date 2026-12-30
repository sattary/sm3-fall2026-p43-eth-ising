"""CLI entry point for symmetry-resolved exact diagonalization sweeps."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import linalg

from eth.diagnostics import (
    canonical_curve,
    eth_window_metrics,
    level_spacing_stats,
    off_diagonal_metrics,
    offdiag_block,
    offdiag_spectral_pairs,
)
from eth.symmetry import build_full_operators, build_sector_operators


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_resolved_case(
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

    r_mean, r_se, r_count = level_spacing_stats(evals)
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
        f"adj(mx)={mx_metrics['mean_adj']:.5f} adj(c2)={c2_metrics['mean_adj']:.5f} "
        f"t_diag={t_diag:.2f}s",
        flush=True,
    )
    return meta


def run_unresolved_case(
    n_sites: int,
    j_coupling: float,
    hx: float,
    hz: float,
    out_dir: Path,
    force: bool = False,
) -> dict[str, object]:
    """Run one full 2^N unresolved control diagonalization."""
    regime = "integrable" if abs(hz) < 1e-12 else "chaotic"
    tag = f"N{n_sites:02d}_{regime}_unresolved"
    meta_path = out_dir / f"{tag}.json"
    npz_path = out_dir / f"{tag}.npz"
    if not force and meta_path.exists() and npz_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    h_full, mx_full, _, c2, _ = build_full_operators(n_sites, j_coupling, hx, hz)
    evals, evecs = linalg.eigh(h_full, overwrite_a=True)
    mx_diag = np.einsum("ij,ij->j", evecs, mx_full @ evecs)
    c2_diag = c2 @ (evecs**2)
    betas = np.linspace(-3.5, 3.5, 401)
    e_can, mx_can = canonical_curve(evals, mx_diag, n_sites, betas)
    _, c2_can = canonical_curve(evals, c2_diag, n_sites, betas)
    r_mean, r_se, r_count = level_spacing_stats(evals)
    dt = time.perf_counter() - t0

    _atomic_savez(npz_path, betas=betas, e_can=e_can, mx_can=mx_can, c2_can=c2_can)
    meta: dict[str, object] = {
        "n_sites": n_sites,
        "regime": regime,
        "dim": 1 << n_sites,
        "r_mean": r_mean,
        "r_se": r_se,
        "r_count": r_count,
        "elapsed_sec": round(dt, 3),
    }
    _atomic_write_json(meta_path, meta)
    print(f"[{tag}] D={1 << n_sites:5d} <r>={r_mean:.4f}+/-{r_se:.4f} t={dt:.2f}s", flush=True)
    return meta


def run_offdiag_case(
    n_sites: int,
    j_coupling: float,
    hx: float,
    out_dir: Path,
    hz_chaotic: float = 0.8090,
    hz_integrable: float = 0.0,
    k_states: int = 120,
    k_center: int = 100,
) -> Path:
    """Save central eigenbasis block and full-bandwidth off-diagonal spectral pairs."""
    payload: dict[str, np.ndarray | np.integer] = {"n_sites": np.int64(n_sites)}
    for tag, hz, use_spin_flip in (
        ("ch", hz_chaotic, False),
        ("int", hz_integrable, True),
    ):
        h_dense, mx_sparse, *_ = build_sector_operators(
            n_sites, j_coupling, hx, hz, use_spin_flip
        )
        evals, evecs = linalg.eigh(h_dense, overwrite_a=True)
        e_sub, mat = offdiag_block(evals, evecs, mx_sparse, k_states=k_states)
        omega, vals = offdiag_spectral_pairs(
            evals, evecs, mx_sparse, k_center=k_center
        )
        payload[f"e_{tag}"] = e_sub
        payload[f"mat_{tag}"] = mat
        payload[f"w_{tag}"] = omega
        payload[f"v_{tag}"] = vals
        payload[f"dim_{tag}"] = np.int64(len(evals))

    out_path = out_dir / f"N{n_sites:02d}_offdiag.npz"
    _atomic_savez(out_path, **payload)
    print(
        f"[offdiag N={n_sites}] D_ch={int(payload['dim_ch'])} D_int={int(payload['dim_int'])} "
        f"block={k_states} pairs_ch={payload['w_ch'].size} pairs_int={payload['w_int'].size} "
        f"w_max_ch={float(np.max(payload['w_ch'])):.3f} "
        f"w_max_int={float(np.max(payload['w_int'])):.3f} wrote {out_path.name}",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Symmetry-resolved ED sweep for 1D MFIM.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12, 14])
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--hx", type=float, default=0.9045)
    parser.add_argument("--hz-list", type=float, nargs="+", default=[0.0, 0.8090])
    parser.add_argument("--unresolved", type=int, nargs="*", default=[8, 10, 12])
    parser.add_argument("--out-dir", type=Path, default=Path("../data"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--only-offdiag",
        type=int,
        default=None,
        metavar="N",
        help="Only save the N=16-style off-diagonal block for chain length N (no sweep/summary).",
    )
    parser.add_argument(
        "--save-offdiag-n",
        type=int,
        nargs="+",
        default=None,
        metavar="N",
        help="After the sweep, also save off-diagonal blocks for these chain lengths.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only_offdiag is not None:
        run_offdiag_case(args.only_offdiag, args.J, args.hx, args.out_dir)
        return

    cases = [
        run_resolved_case(n, args.J, args.hx, hz, args.out_dir, force=args.force)
        for n in args.sizes
        for hz in args.hz_list
    ]
    unresolved = [
        run_unresolved_case(n, args.J, args.hx, hz, args.out_dir, force=args.force)
        for n in args.unresolved
        for hz in args.hz_list
    ]
    for n in args.save_offdiag_n or []:
        run_offdiag_case(n, args.J, args.hx, args.out_dir)
    _atomic_write_json(args.out_dir / "summary.json", {"cases": cases, "unresolved": unresolved})


if __name__ == "__main__":
    main()
