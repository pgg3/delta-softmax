#!/usr/bin/env python3
"""Generate Figure 2(b): Thresholded cosine erasure kernel response + 2D unit-circle inset (Scheme A, Matplotlib default font)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from palette import SCHEME_A, apply_mpl_defaults


def build_fig2b_kernel(out_path: Path) -> None:
    # Strictly use Matplotlib default font family (DejaVu Sans)
    apply_mpl_defaults(
        **{
            "font.size": 9.5,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.8,
            "axes.linewidth": 1.05,
        }
    )

    kappa = 0.36
    fig, ax = plt.subplots(figsize=(3.55, 2.75))

    s_neg = np.linspace(-1.0, kappa, 100)
    s_pos = np.linspace(kappa, 1.0, 200)
    s_all = np.linspace(-1.0, 1.0, 300)

    y_relu = np.maximum(0.0, s_all)
    y_cap_pos = ((s_pos - kappa) / (1.0 - kappa)) ** 2

    # Subtle grid matching Fig. 1b and Fig. 3
    ax.grid(True, linestyle="--", alpha=0.55, color=SCHEME_A["grid"], zorder=0)
    ax.set_axisbelow(True)

    # Shaded 50% random leakage wedge under Raw ReLU on [0, kappa]
    s_leak = np.linspace(0.0, kappa, 80)
    ax.fill_between(
        s_leak, 0.0, s_leak, color=SCHEME_A["comp_bg"], alpha=0.88, zorder=1
    )

    # Shaded exact zero-decay band along [-1, kappa]
    ax.fill_between(
        [-1.0, kappa], -0.028, 0.028, color=SCHEME_A["keep_bg"], alpha=0.96, zorder=2
    )

    # Vertical threshold line at kappa
    ax.plot(
        [kappa, kappa], [0.0, 0.72],
        color=SCHEME_A["erase"], linestyle=":", linewidth=1.2, zorder=2,
    )

    # Curves (Delta-Softmax in flagship Cobalt Blue matching Fig. 1b & Fig. 3; Raw ReLU in Charcoal Slate)
    ax.plot(
        s_pos, y_cap_pos,
        color=SCHEME_A["ours"], linewidth=2.35, label="Delta-Softmax", zorder=4,
    )
    ax.plot(
        s_neg, np.zeros_like(s_neg),
        color=SCHEME_A["keep"], linewidth=2.4, zorder=4,
    )
    ax.plot(
        s_all, y_relu,
        color=SCHEME_A["base"], linestyle="--", linewidth=1.5, label="Raw ReLU", zorder=3,
    )
    ax.scatter(
        [kappa], [0.0],
        color=SCHEME_A["erase"], edgecolor="white", linewidth=0.7, s=30, zorder=5,
    )

    # Top horizontal legend outside plot box (borderless matching Fig. 1b & Fig. 3)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
        borderaxespad=0.0,
    )

    # Clean non-overlapping annotations
    ax.text(
        -0.46, 0.075, "Exact 0-decay",
        color=SCHEME_A["keep_dark"], fontsize=8.4, fontweight="bold", ha="center", va="bottom",
    )

    ax.annotate(
        "50% leak",
        xy=(0.22, 0.14),
        xytext=(0.22, 0.76),
        color=SCHEME_A["comp_dark"],
        fontsize=8.2,
        ha="center",
        zorder=6,
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["comp_arrow"], lw=0.95, shrinkA=1, shrinkB=2),
    )

    ax.annotate(
        r"$C^1$ at $\kappa$",
        xy=(kappa + 0.015, -0.008),
        xytext=(0.83, 0.055),
        color=SCHEME_A["erase_dark"],
        fontsize=8.2,
        ha="center",
        va="center",
        arrowprops=dict(
            arrowstyle="->",
            color=SCHEME_A["erase"],
            lw=0.95,
            shrinkA=2,
            shrinkB=2,
            connectionstyle="arc3,rad=-0.18",
        ),
    )

    # Axes formatting (clean open top/right spines)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SCHEME_A["spine"])
    ax.spines["bottom"].set_color(SCHEME_A["spine"])
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(-0.06, 1.04)
    ax.set_xticks([-1.0, 0.0, kappa, 1.0])
    ax.set_xticklabels([r"$-1$", r"$0$", r"$\kappa$", r"$1$"])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"Cosine Similarity $\hat{u}_\tau^\top \hat{w}_p$", labelpad=3)
    ax.set_ylabel("Erasure Kernel", labelpad=3)

    # Minimal 2D unit-circle slice inset in open upper-left quadrant
    ax_in = ax.inset_axes([0.04, 0.33, 0.42, 0.63])
    ax_in.set_aspect("equal")
    ax_in.set_xlim(-1.35, 1.50)
    ax_in.set_ylim(-1.62, 1.38)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor(SCHEME_A["border_light"])
        sp.set_linewidth(0.8)
    ax_in.set_facecolor((1.0, 1.0, 1.0, 0.94))

    # Active cap wedge centered strictly on erasure query u_tau (32 deg, half-angle 30 deg -> [2, 62])
    au_deg = 32.0
    th_c, th_h = au_deg, 30.0
    t1, t2 = np.deg2rad(th_c - th_h), np.deg2rad(th_c + th_h)
    wedge = mpatches.Wedge(
        (0, 0), 1.0, th_c - th_h, th_c + th_h,
        facecolor=SCHEME_A["erase_bg"], edgecolor="none", zorder=1,
    )
    ax_in.add_patch(wedge)

    # Cold arc & active cap arc
    ang_cold = np.linspace(t2, t1 + 2 * np.pi, 160)
    ang_cap = np.linspace(t1, t2, 60)
    ax_in.plot(np.cos(ang_cold), np.sin(ang_cold), color=SCHEME_A["keep"], lw=1.75, zorder=2)
    ax_in.plot(np.cos(ang_cap), np.sin(ang_cap), color=SCHEME_A["erase"], lw=1.95, zorder=3)
    ax_in.plot([0, np.cos(t1)], [0, np.sin(t1)], color=SCHEME_A["erase"], ls="--", lw=0.75, alpha=0.75)
    ax_in.plot([0, np.cos(t2)], [0, np.sin(t2)], color=SCHEME_A["erase"], ls="--", lw=0.75, alpha=0.75)

    # Vectors u_tau (cone center) and w_p (page key inside erase cap)
    aw = np.deg2rad(12.0)
    au = np.deg2rad(au_deg)
    ax_in.annotate(
        "", xy=(np.cos(aw), np.sin(aw)), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=SCHEME_A["erase"], lw=1.1, mutation_scale=7),
    )
    ax_in.annotate(
        "", xy=(np.cos(au), np.sin(au)), xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=SCHEME_A["ours"], lw=1.1, mutation_scale=7),
    )
    ax_in.scatter(
        [np.cos(np.deg2rad(145)), np.cos(np.deg2rad(228))],
        [np.sin(np.deg2rad(145)), np.sin(np.deg2rad(228))],
        color=SCHEME_A["keep"], s=16, zorder=4,
    )
    ax_in.scatter([0], [0], color=SCHEME_A["ink"], s=8, zorder=4)

    ax_in.text(1.08 * np.cos(aw) + 0.05, 1.08 * np.sin(aw) - 0.10, r"$\hat{w}_p$", color=SCHEME_A["erase_dark"], fontsize=8.0)
    ax_in.text(1.06 * np.cos(au) + 0.04, 1.06 * np.sin(au) + 0.06, r"$\hat{u}_\tau$", color=SCHEME_A["ours_dark"], fontsize=8.0)
    ax_in.text(0.02, -1.42, "2D cosine cone", color=SCHEME_A["base"], fontsize=7.4, ha="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    here = Path(__file__).resolve()
    paper_dir = (
        here.parents[4] / "paper"
        if len(here.parents) > 4 and (here.parents[4] / "paper" / "main.tex").is_file()
        else here.parents[2] / "build" / "paper"
    )
    default_out = paper_dir / "figures" / "fig2b_kernel.pdf"
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=default_out)
    build_fig2b_kernel(parser.parse_args().out)


if __name__ == "__main__":
    main()
