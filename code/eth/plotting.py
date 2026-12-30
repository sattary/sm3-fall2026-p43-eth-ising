"""Publication-grade Nature/PRL-style vector figure builders for P43."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from .diagnostics import R_GOE, R_POISSON, goe_surmise, level_spacing_ratios, poisson_surmise

# Colorblind-safe Okabe-Ito / Nature-aligned palette (verified >= 3:1 on white).
TEAL = "#0F6B68"
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GOLD = "#A6761D"
CHARCOAL = "#3A3A3A"
INK = "#111111"
WINDOW_TINT = "#EAF3F2"
PREASYMP_TINT = "#F2F2F2"

NATURE_RC: dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "cm",
    "font.size": 8.0,
    "axes.labelsize": 8.8,
    "axes.titlesize": 8.5,
    "axes.linewidth": 0.65,
    "axes.edgecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3.2,
    "xtick.minor.size": 1.7,
    "ytick.major.size": 3.2,
    "ytick.minor.size": 1.7,
    "xtick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.major.width": 0.6,
    "ytick.minor.width": 0.45,
    "legend.fontsize": 7.0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def _style_inset(ax: mpl.axes.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_edgecolor("#444444")
    ax.tick_params(which="both", direction="in", labelsize=6.0, length=2.0, width=0.5, pad=1.8)


def plot_diagonal_scatter(data_dir: Path, out_path: Path) -> None:
    """Figure 1: diagonal <sigma_1^x> vs E/(NJ) with zoomed central-window insets."""
    with mpl.rc_context(NATURE_RC):
        fig, axes = plt.subplots(
            1, 2, figsize=(6.55, 2.90), sharey=True, layout="constrained"
        )
        panels = [
            (axes[0], "a", "integrable", r"Integrable ($h_z = 0$)"),
            (axes[1], "b", "chaotic", r"Non-integrable ($h_z = 0.8090$)"),
        ]

        for ax, letter, regime, subtitle in panels:
            d10 = np.load(data_dir / f"N10_{regime}.npz")
            d18 = np.load(data_dir / f"N18_{regime}.npz")
            n10, n18 = len(d10["e_density"]), len(d18["e_density"])
            order = np.argsort(d18["e_can"])
            e_can = d18["e_can"][order]
            mx_can = d18["mx_can"][order]

            ax.axvspan(-0.25, 0.25, color=WINDOW_TINT, zorder=0, lw=0)
            ax.scatter(
                d18["e_density"],
                d18["mx_diag"],
                s=3.4,
                color=TEAL,
                alpha=0.34,
                edgecolors="none",
                zorder=2,
                label=rf"$N=18\;(D={n18})$",
            )
            ax.scatter(
                d10["e_density"],
                d10["mx_diag"],
                s=17.0,
                marker="^",
                facecolors="none",
                edgecolors=VERMILLION,
                linewidths=0.85,
                alpha=0.92,
                zorder=3,
                label=rf"$N=10\;(D={n10})$",
            )
            ax.plot(
                e_can,
                mx_can,
                color=INK,
                lw=1.25,
                zorder=4,
                label=r"$\langle\sigma_1^x\rangle_{\mathrm{can}}$",
            )

            ax.text(
                -0.02,
                1.045,
                letter,
                transform=ax.transAxes,
                fontsize=10.5,
                fontweight="bold",
                va="bottom",
                ha="left",
                color=INK,
            )
            ax.text(
                0.055,
                1.045,
                subtitle,
                transform=ax.transAxes,
                fontsize=8.6,
                va="bottom",
                ha="left",
                color=INK,
            )
            ax.set_xlabel(r"$E_\alpha / (NJ)$")
            ax.set_xlim(-1.55, 1.58)
            ax.set_ylim(-0.74, 0.72)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.legend(loc="upper left", handletextpad=0.35, labelspacing=0.3)

            # Zoomed central-band inset exposing 6x chaotic collapse and O(1/N) shift.
            ins = ax.inset_axes([0.59, 0.07, 0.38, 0.32])
            ins.scatter(
                d18["e_density"],
                d18["mx_diag"],
                s=2.6,
                color=TEAL,
                alpha=0.45,
                edgecolors="none",
                zorder=2,
            )
            ins.scatter(
                d10["e_density"],
                d10["mx_diag"],
                s=14.0,
                marker="^",
                facecolors="none",
                edgecolors=VERMILLION,
                linewidths=0.75,
                alpha=0.9,
                zorder=3,
            )
            ins.plot(e_can, mx_can, color=INK, lw=1.05, zorder=4)
            ins.set_xlim(-0.12, 0.12)
            ins.set_ylim(-0.16, 0.19)
            ins.set_xticks([-0.1, 0.0, 0.1])
            ins.set_yticks([-0.1, 0.0, 0.1])
            _style_inset(ins)

        axes[0].set_ylabel(r"$\langle E_\alpha | \sigma_1^x | E_\alpha \rangle$")
        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)


def plot_scaling_and_r(data_dir: Path, out_path: Path) -> None:
    """Figure 2: (a) finite-size diagonal scatter; (b) <r> vs N; (c) N=18 bulk P(r)."""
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
    evals18 = np.load(data_dir / "N18_chaotic.npz")["evals"]
    r18_bulk = level_spacing_ratios(evals18)

    with mpl.rc_context(NATURE_RC):
        fig, (ax1, ax2, ax3) = plt.subplots(
            1,
            3,
            figsize=(6.65, 2.55),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]},
        )

        # Panel a: diagonal ETH fluctuation scaling
        ax1.axvspan(7.4, 10.6, color=PREASYMP_TINT, zorder=0, lw=0)
        ax1.text(
            9.25,
            0.325,
            "Pre-asymp.",
            fontsize=5.6,
            color="#555555",
            ha="center",
            va="top",
        )
        ax1.semilogy(
            ns,
            [c["mx"]["mean_adj"] for c in ch],
            color=TEAL,
            marker="o",
            ms=4.6,
            lw=1.35,
            label=r"Chaotic $\sigma_1^x$",
        )
        ax1.semilogy(
            ns,
            [c["c2"]["mean_adj"] for c in ch],
            color=BLUE,
            marker="s",
            ms=4.2,
            lw=1.35,
            label=r"Chaotic $\sigma_1^z\sigma_3^z$",
        )
        ax1.semilogy(
            ns,
            [c["mx"]["mean_adj"] for c in it],
            color=VERMILLION,
            marker="^",
            mfc="white",
            ms=4.8,
            lw=1.2,
            ls="--",
            label=r"Integrable $\sigma_1^x$",
        )
        ax1.semilogy(
            ns,
            [c["c2"]["mean_adj"] for c in it],
            color=GOLD,
            marker="D",
            mfc="white",
            ms=4.2,
            lw=1.2,
            ls=":",
            label=r"Integrable $\sigma_1^z\sigma_3^z$",
        )

        ref = ch[3]["mx"]["mean_adj"] * np.sqrt(ds[3] / ds) * 0.64
        ax1.semilogy(
            ns[3:],
            ref[3:],
            color="#555555",
            lw=1.0,
            ls="-.",
            label=r"$\propto D^{-1/2}$",
        )
        ax1.text(
            16.1,
            ref[4] * 0.72,
            r"$D^{-1/2}$",
            fontsize=7.3,
            color="#444444",
            ha="center",
            va="top",
            rotation=-24,
        )

        ax1.text(
            -0.02,
            1.045,
            "a",
            transform=ax1.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=INK,
        )
        ax1.text(
            0.055,
            1.045,
            "Diagonal scatter",
            transform=ax1.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="left",
            color=INK,
        )
        ax1.set_xlabel(r"Chain length $N$")
        ax1.set_ylabel(r"$\Delta_{\mathrm{adj}} O$")
        ax1.set_xticks(ns)
        ax1.set_xlim(7.4, 18.6)
        ax1.set_ylim(3.6e-3, 0.36)
        ax1.legend(
            loc="lower left",
            fontsize=6.3,
            handlelength=1.7,
            labelspacing=0.28,
        )

        # Panel b: bulk level-spacing ratio <r> with N=18 P(r) distribution inset
        ax2.axvspan(7.4, 10.6, color=PREASYMP_TINT, zorder=0, lw=0)
        ax2.axhline(R_GOE, color=TEAL, ls="--", lw=0.85, alpha=0.75, zorder=1)
        ax2.axhline(R_POISSON, color=VERMILLION, ls="--", lw=0.85, alpha=0.75, zorder=1)
        ax2.text(
            18.45,
            R_GOE + 0.014,
            "GOE (0.531)",
            color=TEAL,
            fontsize=6.8,
            ha="right",
            va="bottom",
        )
        ax2.text(
            18.45,
            R_POISSON + 0.014,
            "Poisson (0.386)",
            color=VERMILLION,
            fontsize=6.8,
            ha="right",
            va="bottom",
        )

        ax2.errorbar(
            ns,
            [c["r_mean"] for c in ch],
            yerr=[c["r_se"] for c in ch],
            color=TEAL,
            marker="o",
            ms=4.5,
            lw=1.3,
            capsize=2.2,
            elinewidth=0.85,
            label="Chaotic (resolved)",
            zorder=4,
        )
        ax2.errorbar(
            ns,
            [c["r_mean"] for c in it],
            yerr=[c["r_se"] for c in it],
            color=VERMILLION,
            marker="^",
            mfc="white",
            ms=4.7,
            lw=1.2,
            ls="--",
            capsize=2.2,
            elinewidth=0.85,
            label="Integrable (resolved)",
            zorder=3,
        )
        ax2.errorbar(
            [c["n_sites"] for c in un],
            [c["r_mean"] for c in un],
            yerr=[c["r_se"] for c in un],
            color=CHARCOAL,
            marker="x",
            ms=4.8,
            lw=1.1,
            ls=":",
            capsize=2.2,
            elinewidth=0.85,
            label="Chaotic (unresolved)",
            zorder=3,
        )

        ax2.text(
            -0.02,
            1.045,
            "b",
            transform=ax2.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=INK,
        )
        ax2.text(
            0.055,
            1.045,
            "Level-spacing ratio",
            transform=ax2.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="left",
            color=INK,
        )
        ax2.set_xlabel(r"Chain length $N$")
        ax2.set_ylabel(r"$\langle r \rangle$")
        ax2.set_xticks(ns)
        ax2.set_xlim(7.4, 18.6)
        ax2.set_ylim(0.0, 0.78)
        ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax2.legend(
            loc="upper right",
            bbox_to_anchor=(1.0, 0.99),
            handlelength=1.6,
            labelspacing=0.22,
            fontsize=6.1,
        )

        # Panel c: empirical N=18 bulk P(r) histogram vs exact Atas et al. (2013) surmises
        r_grid = np.linspace(0.0, 1.0, 200)
        ax3.hist(
            r18_bulk,
            bins=14,
            range=(0.0, 1.0),
            density=True,
            color=TEAL,
            alpha=0.34,
            edgecolor=TEAL,
            linewidth=0.55,
            zorder=2,
        )
        ax3.plot(
            r_grid,
            goe_surmise(r_grid),
            color=TEAL,
            lw=1.2,
            zorder=3,
            label="GOE",
        )
        ax3.plot(
            r_grid,
            poisson_surmise(r_grid),
            color=VERMILLION,
            lw=1.0,
            ls="--",
            zorder=3,
            label="Poisson",
        )
        ax3.text(
            -0.02,
            1.045,
            "c",
            transform=ax3.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
            ha="left",
            color=INK,
        )
        ax3.text(
            0.055,
            1.045,
            r"Spacing density ($N = 18$)",
            transform=ax3.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="left",
            color=INK,
        )
        ax3.set_xlabel(r"$r$")
        ax3.set_ylabel(r"$P(r)$")
        ax3.set_xlim(0.0, 1.0)
        ax3.set_ylim(0.0, 2.15)
        ax3.set_xticks([0.0, 0.5, 1.0])
        ax3.set_yticks([0.0, 1.0, 2.0])
        ax3.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax3.legend(
            loc="upper right",
            handlelength=1.6,
            labelspacing=0.25,
            fontsize=6.5,
        )

        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)


def plot_offdiag_anatomy(data_dir: Path, out_path: Path) -> dict[str, float | int]:
    """Figure 3: N=16 off-diagonal sigma_1^x anatomy (heatmap, envelope, Gaussianity)."""
    with np.load(data_dir / "N16_offdiag.npz") as data:
        e_ch, mat_ch = data["e_ch"], data["mat_ch"]
        e_int, mat_int = data["e_int"], data["mat_int"]
        w_ch, v_ch = data["w_ch"], data["v_ch"]
        w_int, v_int = data["w_int"], data["v_int"]
        dim_ch, dim_int = int(data["dim_ch"]), int(data["dim_int"])

    floor, ceil = -4.5, -0.5

    def _log_abs(mat: np.ndarray) -> np.ndarray:
        return np.clip(np.log10(np.maximum(np.abs(mat), 10.0**floor)), floor, ceil)

    log_ch = _log_abs(mat_ch)
    log_int = _log_abs(mat_int)
    img = np.where(np.triu(np.ones_like(log_ch, dtype=bool), k=1), log_ch, log_int)
    np.fill_diagonal(img, np.nan)
    cmap = mpl.colormaps["GnBu"].with_extremes(bad="white")

    # Panel b: 25 uniform frequency bins over full physical bandwidth [0, 20].
    edges_b = np.linspace(0.0, 20.0, 26)
    centers_b = 0.5 * (edges_b[:-1] + edges_b[1:])

    def _binned_rms(omega: np.ndarray, vals: np.ndarray, dim: int) -> np.ndarray:
        counts, _ = np.histogram(omega, bins=edges_b)
        sums, _ = np.histogram(
            omega, bins=edges_b, weights=vals.astype(np.float64) ** 2
        )
        rms = np.full_like(centers_b, np.nan)
        valid = counts >= 40
        rms[valid] = np.sqrt(dim * sums[valid] / counts[valid])
        return rms

    rms_ch = _binned_rms(w_ch, v_ch, dim_ch)
    rms_int = _binned_rms(w_int, v_int, dim_int)
    # Drop machine-precision selection-rule zeros before the log-axis plot.
    rms_int_plot = np.where(rms_int >= 1e-10, rms_int, np.nan)

    # Panel c: zero-noise apples-to-apples Gaussianity shell for both regimes.
    cutoff = 1.20
    shell_ch = (w_ch > 0.0) & (w_ch <= cutoff)
    shell_int = (w_int > 0.0) & (w_int <= cutoff)
    vals_ch = v_ch[shell_ch].astype(np.float64)
    vals_int = v_int[shell_int].astype(np.float64)
    sigma_ch = float(np.sqrt(np.mean(vals_ch**2))) if vals_ch.size else float("nan")
    sigma_int = float(np.sqrt(np.mean(vals_int**2))) if vals_int.size else float("nan")
    if not (sigma_ch > 1e-4 and sigma_int > 1e-4):
        cutoff = 1.5
        shell_ch = (w_ch > 0.0) & (w_ch <= cutoff)
        shell_int = (w_int > 0.0) & (w_int <= cutoff)
        vals_ch = v_ch[shell_ch].astype(np.float64)
        vals_int = v_int[shell_int].astype(np.float64)
        sigma_ch = float(np.sqrt(np.mean(vals_ch**2))) if vals_ch.size else float("nan")
        sigma_int = float(np.sqrt(np.mean(vals_int**2))) if vals_int.size else float("nan")
    assert sigma_ch > 1e-4, f"Chaotic shell sigma too small: {sigma_ch}"
    assert sigma_int > 1e-4, f"Integrable shell sigma too small: {sigma_int}"
    gamma_ch = float(np.mean(vals_ch**2) / np.mean(np.abs(vals_ch)) ** 2)
    gamma_int = float(np.mean(vals_int**2) / np.mean(np.abs(vals_int)) ** 2)
    x_ch, x_int = vals_ch / sigma_ch, vals_int / sigma_int

    with mpl.rc_context(NATURE_RC):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1,
            3,
            figsize=(6.65, 1.90),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.05, 1.12, 1.05]},
        )
        fig.get_layout_engine().set(
            rect=(0, 0, 0.99, 1), w_pad=0.055, h_pad=0.04, wspace=0.025
        )

        # Panel a: split-triangle eigenbasis heatmap
        im = ax_a.imshow(
            img,
            origin="upper",
            extent=(0, 120, 120, 0),
            cmap=cmap,
            vmin=floor,
            vmax=ceil,
            interpolation="nearest",
            aspect="equal",
        )
        ax_a.plot([0, 119], [0, 119], color=INK, lw=0.7, ls="--", alpha=0.8, zorder=4)
        pill = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88)
        ax_a.text(
            0.985,
            0.975,
            "Chaotic",
            transform=ax_a.transAxes,
            ha="right",
            va="top",
            color=TEAL,
            fontweight="bold",
            fontsize=6.9,
            bbox=pill,
            zorder=5,
        )
        ax_a.text(
            0.015,
            0.025,
            "Integrable",
            transform=ax_a.transAxes,
            ha="left",
            va="bottom",
            color=VERMILLION,
            fontweight="bold",
            fontsize=6.9,
            bbox=pill,
            zorder=5,
        )
        ax_a.set_xticks([0, 60, 120])
        ax_a.set_yticks([0, 60, 120])
        ax_a.set_xlabel(r"Eigenstate index $\beta$")
        ax_a.set_ylabel(r"Eigenstate index $\alpha$")
        cbar = fig.colorbar(im, ax=ax_a, fraction=0.045, pad=0.025, aspect=16)
        cbar.set_ticks([-4.5, -3.0, -1.5, -0.5])
        cbar.set_ticklabels([r"$\leq -4.5$", "$-3.0$", "$-1.5$", "$-0.5$"])
        cbar.ax.tick_params(labelsize=6.4, length=2.0, width=0.5, pad=1.5)
        cbar.set_label(r"$\log_{10}|(\sigma_1^x)_{\alpha\beta}|$", fontsize=7.4, labelpad=5)
        cbar.outline.set_linewidth(0.5)
        cbar.outline.set_edgecolor("#444444")

        # Panel b: full-bandwidth Srednicki spectral envelope
        rng = np.random.default_rng(43)
        band_mask = (w_ch > 0.0) & (w_ch <= 20.0)
        band_idx = np.flatnonzero(band_mask)
        idx = rng.choice(
            band_idx, size=min(2500, len(band_idx)), replace=False
        )
        y_sub = np.sqrt(float(dim_ch)) * np.abs(v_ch[idx].astype(np.float64))
        ax_b.scatter(
            w_ch[idx],
            y_sub,
            s=1.0,
            color=TEAL,
            alpha=0.10,
            edgecolors="none",
            zorder=1,
        )
        line_ch = ax_b.semilogy(
            centers_b,
            rms_ch,
            color=TEAL,
            marker="o",
            ms=3.6,
            lw=1.3,
            label="Chaotic",
            zorder=4,
        )[0]
        line_int = ax_b.semilogy(
            centers_b,
            rms_int_plot,
            color=VERMILLION,
            marker="^",
            mfc="white",
            ms=4.2,
            lw=1.0,
            ls="--",
            label="Integrable",
            zorder=3,
        )[0]
        ax_b.set_xlabel(r"$\omega = |E_\beta - E_\alpha|$")
        ax_b.set_ylabel(
            r"$\sqrt{D}\,|(\sigma_1^x)_{\alpha\beta}|_{\mathrm{rms}}$"
        )
        ax_b.set_xlim(0.0, 20.5)
        ax_b.set_xticks([0, 5, 10, 15, 20])
        ax_b.set_ylim(8e-5, 2.5)
        ax_b.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax_b.legend(
            handles=[line_ch, line_int],
            loc="lower left",
            handlelength=1.7,
            labelspacing=0.25,
            fontsize=6.4,
        )

        # Panel c: rescaled off-diagonal matrix-element density
        edges_c = np.linspace(-4.6, 4.6, 35)
        width_c = edges_c[1] - edges_c[0]
        w_ch_hist = np.full(len(x_ch), 1.0 / (len(x_ch) * width_c))
        w_int_hist = np.full(len(x_int), 1.0 / (len(x_int) * width_c))
        ax_c.hist(
            x_ch,
            bins=edges_c,
            weights=w_ch_hist,
            histtype="stepfilled",
            color=TEAL,
            alpha=0.35,
            edgecolor=TEAL,
            linewidth=0.7,
            label="Chaotic",
            zorder=2,
        )
        ax_c.hist(
            x_int,
            bins=edges_c,
            weights=w_int_hist,
            histtype="step",
            color=VERMILLION,
            linewidth=1.0,
            linestyle="--",
            label="Integrable",
            zorder=3,
        )
        x_grid = np.linspace(-4.6, 4.6, 500)
        ax_c.plot(
            x_grid,
            np.exp(-0.5 * x_grid**2) / np.sqrt(2.0 * np.pi),
            color=INK,
            lw=1.25,
            label=r"$\mathcal{N}(0,1)$",
            zorder=4,
        )
        ax_c.set_yscale("log")
        ax_c.set_xlim(-4.6, 4.6)
        ax_c.set_ylim(2e-4, 9.5)
        ax_c.set_xlabel(r"$x = M_{\alpha\beta}/\sigma_{\mathrm{off}}$")
        ax_c.set_ylabel(r"$P(x)$")
        ax_c.legend(
            loc="upper right",
            handlelength=1.35,
            labelspacing=0.22,
            fontsize=6.0,
        )

        for ax, letter, title in (
            (ax_a, "a", "Eigenbasis matrix"),
            (ax_b, "b", "Spectral function"),
            (ax_c, "c", "Matrix-element density"),
        ):
            ax.text(
                -0.035,
                1.045,
                letter,
                transform=ax.transAxes,
                fontsize=10.5,
                fontweight="bold",
                va="bottom",
                ha="left",
                color=INK,
            )
            ax.text(
                0.06,
                1.045,
                title,
                transform=ax.transAxes,
                fontsize=8.5,
                va="bottom",
                ha="left",
                color=INK,
            )

        fig.savefig(out_path, metadata={"Creator": "", "Producer": ""})
        plt.close(fig)

    return {
        "cutoff": cutoff,
        "omega_cut": cutoff,
        "omega_max_ch": float(np.max(w_ch)),
        "n_pairs_ch": int(np.sum(shell_ch)),
        "n_pairs_int": int(np.sum(shell_int)),
        "sigma_ch": sigma_ch,
        "sigma_int": sigma_int,
        "gamma_ch": gamma_ch,
        "gamma_int": gamma_int,
    }
