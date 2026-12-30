"""Generate publication-ready vector figures from symmetry-resolved ED outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Palette aligned with the course LaTeX template and Okabe-Ito contrast guidelines.
TEAL = "#176B69"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GOLD = "#A37626"
CHARCOAL = "#333333"
GRAY = "#666666"

R_GOE = 0.5307
R_POISSON = 2.0 * np.log(2.0) - 1.0


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_diagonal_scatter(data_dir: Path, out_path: Path) -> None:
    """Figure 1: <E_alpha|sigma_1^x|E_alpha> vs E_alpha/(NJ) for N=10 and N=18."""
    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 2.85), sharey=True, layout="constrained"
    )
    panels = [
        (axes[0], "integrable", r"(a) Integrable ($h_z = 0$)"),
        (axes[1], "chaotic", r"(b) Non-integrable ($h_z = 0.8090$)"),
    ]

    for ax, regime, title in panels:
        d10 = np.load(data_dir / f"N10_{regime}.npz")
        d18 = np.load(data_dir / f"N18_{regime}.npz")
        n10, n18 = len(d10["e_density"]), len(d18["e_density"])

        ax.axvspan(-0.25, 0.25, color="#E8F1F1", alpha=0.75, zorder=0, lw=0)
        ax.scatter(
            d18["e_density"],
            d18["mx_diag"],
            s=4.0,
            color=TEAL,
            alpha=0.35,
            edgecolors="none",
            zorder=2,
            label=rf"$N=18\;(D={n18})$",
        )
        ax.scatter(
            d10["e_density"],
            d10["mx_diag"],
            s=18.0,
            marker="^",
            facecolors="none",
            edgecolors=VERMILLION,
            linewidths=0.85,
            alpha=0.9,
            zorder=3,
            label=rf"$N=10\;(D={n10})$",
        )
        order = np.argsort(d18["e_can"])
        ax.plot(
            d18["e_can"][order],
            d18["mx_can"][order],
            color="#111111",
            lw=1.35,
            zorder=4,
            label=r"$\langle\sigma_1^x\rangle_{\mathrm{can}}$",
        )
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"$E_\alpha / (N J)$")
        ax.set_xlim(-1.55, 1.60)
        ax.set_ylim(-0.75, 0.72)
        ax.legend(
            loc="upper left",
            frameon=True,
            framealpha=0.92,
            edgecolor="#CCCCCC",
            handletextpad=0.4,
            borderpad=0.35,
        )

    axes[0].set_ylabel(r"$\langle E_\alpha | \sigma_1^x | E_\alpha \rangle$")
    fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
    plt.close(fig)


def plot_scaling_and_r(data_dir: Path, out_path: Path) -> None:
    """Figure 2: (a) Exponential vs algebraic ETH scaling; (b) <r> vs N."""
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    ch = sorted(
        [c for c in summary["cases"] if c["regime"] == "chaotic"],
        key=lambda x: x["n_sites"],
    )
    it = sorted(
        [c for c in summary["cases"] if c["regime"] == "integrable"],
        key=lambda x: x["n_sites"],
    )
    un = sorted(
        [c for c in summary["unresolved"] if c["regime"] == "chaotic"],
        key=lambda x: x["n_sites"],
    )

    ns = np.array([c["n_sites"] for c in ch], dtype=float)
    ds = np.array([c["dim"] for c in ch], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85), layout="constrained")

    # Panel (a): adjacent eigenstate fluctuations in |E/(NJ)| <= 0.25
    ax1.semilogy(
        ns,
        [c["mx"]["mean_adj"] for c in ch],
        color=TEAL,
        marker="o",
        ms=5.0,
        lw=1.4,
        label=r"Chaotic $\sigma_1^x$",
    )
    ax1.semilogy(
        ns,
        [c["c2"]["mean_adj"] for c in ch],
        color=BLUE,
        marker="s",
        ms=4.6,
        lw=1.4,
        label=r"Chaotic $\sigma_1^z\sigma_3^z$",
    )
    ax1.semilogy(
        ns,
        [c["mx"]["mean_adj"] for c in it],
        color=VERMILLION,
        marker="^",
        mfc="white",
        ms=5.2,
        lw=1.25,
        ls="--",
        label=r"Integrable $\sigma_1^x$",
    )
    ax1.semilogy(
        ns,
        [c["c2"]["mean_adj"] for c in it],
        color=GOLD,
        marker="D",
        mfc="white",
        ms=4.6,
        lw=1.25,
        ls=":",
        label=r"Integrable $\sigma_1^z\sigma_3^z$",
    )
    # Reference D^{-1/2} guide line over the asymptotic range N = 14..18
    ref = ch[3]["mx"]["mean_adj"] * np.sqrt(ds[3] / ds) * 0.65
    ax1.semilogy(
        ns[3:],
        ref[3:],
        color=GRAY,
        lw=1.05,
        ls="-.",
        label=r"$\propto D^{-1/2}$",
    )
    ax1.set_title(r"(a) Diagonal scatter in $|E/(NJ)| \leq 0.25$", pad=5)
    ax1.set_xlabel(r"Chain length $N$")
    ax1.set_ylabel(r"$\Delta_{\mathrm{adj}} O$")
    ax1.set_xticks(ns)
    ax1.set_ylim(3.8e-3, 0.36)
    ax1.legend(
        loc="lower left",
        ncol=1,
        fontsize=7.2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
        handlelength=1.7,
        borderpad=0.32,
    )

    # Panel (b): mean level-spacing ratio <r>
    ax2.axhline(R_GOE, color=TEAL, ls="--", lw=0.9, alpha=0.75)
    ax2.axhline(R_POISSON, color=VERMILLION, ls="--", lw=0.9, alpha=0.75)
    ax2.text(18.25, R_GOE + 0.015, "GOE (0.531)", color=TEAL, fontsize=7.2, ha="right")
    ax2.text(
        18.25, R_POISSON + 0.015, "Poisson (0.386)", color=VERMILLION, fontsize=7.2, ha="right"
    )

    ax2.errorbar(
        ns,
        [c["r_mean"] for c in ch],
        yerr=[c["r_se"] for c in ch],
        color=TEAL,
        marker="o",
        ms=5.0,
        lw=1.4,
        capsize=2.5,
        label="Chaotic (resolved)",
    )
    ax2.errorbar(
        ns,
        [c["r_mean"] for c in it],
        yerr=[c["r_se"] for c in it],
        color=VERMILLION,
        marker="^",
        mfc="white",
        ms=5.2,
        lw=1.25,
        ls="--",
        capsize=2.5,
        label="Integrable (resolved)",
    )
    ax2.errorbar(
        [c["n_sites"] for c in un],
        [c["r_mean"] for c in un],
        yerr=[c["r_se"] for c in un],
        color=CHARCOAL,
        marker="x",
        ms=5.2,
        lw=1.2,
        ls=":",
        capsize=2.5,
        label="Chaotic (unresolved)",
    )
    ax2.set_title(r"(b) Bulk level-spacing ratio $\langle r \rangle$", pad=5)
    ax2.set_xlabel(r"Chain length $N$")
    ax2.set_ylabel(r"$\langle r \rangle$")
    ax2.set_xticks(ns)
    ax2.set_xlim(7.4, 18.6)
    ax2.set_ylim(0.0, 0.72)
    ax2.legend(
        loc="lower right",
        fontsize=7.2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
        handlelength=1.7,
        borderpad=0.32,
    )

    fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build vector figures for P43.")
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--out-dir", type=Path, default=Path("../paper/figures"))
    args = parser.parse_args()

    _apply_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1 = args.out_dir / "fig1_eth_scatter.pdf"
    f2 = args.out_dir / "fig2_eth_scaling.pdf"
    plot_diagonal_scatter(args.data_dir, f1)
    plot_scaling_and_r(args.data_dir, f2)
    for fp in (f1, f2):
        assert fp.exists() and fp.stat().st_size > 1000, f"Invalid figure output: {fp}"
        print(f"wrote {fp} ({fp.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
