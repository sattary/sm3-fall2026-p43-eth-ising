"""CLI entry point for building P43 publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from eth.plotting import plot_diagonal_scatter, plot_offdiag_anatomy, plot_scaling_and_r


def main() -> None:
    parser = argparse.ArgumentParser(description="Build vector figures for P43.")
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--out-dir", type=Path, default=Path("../paper/figures"))
    parser.add_argument("--force", action="store_true", help="Rebuild existing figures.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1 = args.out_dir / "fig1_eth_scatter.pdf"
    f2 = args.out_dir / "fig2_eth_scaling.pdf"
    f3 = args.out_dir / "fig3_eth_offdiag.pdf"
    jobs = [
        (f1, plot_diagonal_scatter),
        (f2, plot_scaling_and_r),
        (f3, plot_offdiag_anatomy),
    ]
    for fp, builder in jobs:
        protected = fp.name == "fig1_eth_scatter.pdf"
        if fp.exists() and (not args.force or protected):
            reason = "protected; left untouched" if args.force else "exists; use --force to rebuild"
            print(f"kept {fp} ({reason})")
            continue
        if builder is plot_offdiag_anatomy:
            stats = builder(args.data_dir, fp)
            print(
                f"offdiag shell cutoff={stats['cutoff']:.2f} "
                f"n_pairs_ch={stats['n_pairs_ch']} n_pairs_int={stats['n_pairs_int']} "
                f"sigma_ch={stats['sigma_ch']:.6g} sigma_int={stats['sigma_int']:.6g} "
                f"gamma_ch={stats['gamma_ch']:.4f} gamma_int={stats['gamma_int']:.4f}"
            )
        else:
            builder(args.data_dir, fp)
        assert fp.exists() and fp.stat().st_size > 1000, f"Invalid figure output: {fp}"
        print(f"wrote {fp} ({fp.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
