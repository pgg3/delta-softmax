#!/usr/bin/env python3
"""Generate Figure 1(a): Selective erasure and state contraction schematic (Scheme A, Matplotlib default font)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from palette import SCHEME_A, apply_mpl_defaults


def _blend_white(hex_color: str, alpha: float) -> tuple[float, float, float]:
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - alpha + alpha * r, 1.0 - alpha + alpha * g, 1.0 - alpha + alpha * b)


def build_fig1a_geometry(out_path: Path) -> None:
    apply_mpl_defaults()

    w_pt, h_pt = 230.0832, 132.7981
    fig = plt.figure(figsize=(w_pt / 72.0, h_pt / 72.0))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, w_pt)
    ax.set_ylim(0.0, h_pt)
    ax.set_axis_off()

    c_keep = SCHEME_A["keep"]
    c_erase = SCHEME_A["erase"]
    c_erase_dark = SCHEME_A["erase_dark"]
    c_token = SCHEME_A["filler"]
    c_spine = SCHEME_A["spine"]
    c_muted = SCHEME_A["muted"]
    c_ink = SCHEME_A["ink"]
    c_border = SCHEME_A["border_light"]

    # ==================== Top 4-Item Legend ====================
    ly = 120.7
    lsz = 7.4
    leg_items = [
        (11.5, "keep", "System prompt"),
        (85.2, "erase", "Outdated"),
        (138.0, "update", "Update"),
        (183.5, "evicted", "Evicted"),
    ]
    for lx, kind, label in leg_items:
        if kind == "evicted":
            rect = mpatches.Rectangle(
                (lx, ly), lsz, lsz,
                facecolor="white", edgecolor=c_erase, linewidth=0.85, linestyle=(0, (2.2, 1.4)),
            )
            ax.add_patch(rect)
            pad = 1.85
            ax.plot([lx + pad, lx + lsz - pad], [ly + pad, ly + lsz - pad], color=c_erase, lw=0.95)
            ax.plot([lx + pad, lx + lsz - pad], [ly + lsz - pad, ly + pad], color=c_erase, lw=0.95)
        else:
            fill = {"keep": c_keep, "erase": c_erase, "update": c_token}[kind]
            rect = mpatches.Rectangle((lx, ly), lsz, lsz, facecolor=fill, edgecolor=c_spine, linewidth=0.65)
            ax.add_patch(rect)
            if kind == "update":
                circ = mpatches.Circle(
                    (lx + lsz / 2.0, ly + lsz / 2.0), radius=1.75,
                    facecolor="white", edgecolor=c_ink, linewidth=0.65,
                )
                ax.add_patch(circ)
        ax.text(lx + lsz + 2.6, ly + lsz / 2.0 - 0.15, label, fontsize=7.4, color=c_ink, va="center", ha="left")

    # ==================== Column Titles ====================
    col_x0s = [18.55, 91.36, 164.17]
    bw = 8.7723
    bh = 6.316
    row_y0s = [95.65 - r * 9.1232 for r in range(7)]

    col_titles = [
        ("Full Attention", "normal", c_ink),
        ("Scalar Forget", "normal", c_ink),
        ("Delta-Softmax", "bold", c_ink),
    ]
    for cx0, (ctitle, weight, tcol) in zip(col_x0s, col_titles):
        ax.text(cx0 + 3.5 * bw, 108.8, ctitle, fontsize=8.2, fontweight=weight, color=tcol, ha="center", va="center")

    # ==================== Left Time Axis ====================
    ax.text(12.2, 104.8, "1", fontsize=6.4, color=c_muted, ha="center", va="center")
    ax.annotate(
        "", xy=(12.2, 39.2), xytext=(12.2, 101.8),
        arrowprops=dict(arrowstyle="-|>", color=c_spine, lw=0.95, mutation_scale=6.5, shrinkA=0, shrinkB=0),
    )
    ax.text(12.2, 35.2, r"$T$", fontsize=6.5, color=c_muted, ha="center", va="center")
    ax.text(5.2, 71.5, r"Time $t$", fontsize=7.5, color=c_spine, rotation=90, ha="center", va="center")
    ax.text(9.8, 28.1, "KV", fontsize=7.2, color=c_spine, ha="center", va="center")

    # Token base colors across j = 0..6:
    # j=0: System prompt (keep), j=1 & j=3: Outdated (erase), all remaining blocks share the same neutral slate fill
    token_colors = [c_keep, c_erase, c_token, c_erase, c_token, c_token, c_token]

    def _draw_dot(cx: float, cy: float, alpha: float = 1.0) -> None:
        circ = mpatches.Circle(
            (cx, cy), radius=1.72,
            facecolor="white",
            edgecolor=_blend_white(c_ink, alpha),
            linewidth=0.65,
            zorder=5,
        )
        ax.add_patch(circ)

    # ==================== 7 Growing Sequence Rows ====================
    for col_idx, cx0 in enumerate(col_x0s):
        for r, y0 in enumerate(row_y0s):
            for j in range(r + 1):
                x0 = cx0 + j * bw
                base_col = token_colors[j]

                if col_idx == 0:
                    # Full Attention: no decay, stale blocks persist
                    fc = base_col
                    ax.add_patch(mpatches.Rectangle((x0, y0), bw, bh, facecolor=fc, edgecolor="none", zorder=2))
                    if (r == 4 and j == 4) or (r == 5 and j == 5):
                        _draw_dot(x0 + bw / 2.0, y0 + bh / 2.0)

                elif col_idx == 1:
                    # Scalar Forget: uniform age decay weakens early persistent & outdated tokens alike
                    age = r - j
                    alpha = max(0.14, 0.72 ** age)
                    fc = _blend_white(base_col, alpha)
                    ax.add_patch(mpatches.Rectangle((x0, y0), bw, bh, facecolor=fc, edgecolor="none", zorder=2))
                    if (r == 4 and j == 4) or (r == 5 and j == 5):
                        _draw_dot(x0 + bw / 2.0, y0 + bh / 2.0)

                else:
                    # Delta-Softmax: exact 0-decay on j=0, selective erasure on j=1 (from r>=4) and j=3 (from r>=5)
                    erased = (j == 1 and r >= 4) or (j == 3 and r >= 5)
                    if erased:
                        ax.add_patch(mpatches.Rectangle((x0, y0), bw, bh, facecolor="white", edgecolor="none", zorder=2))
                        ax.plot(
                            [x0 + 2.3, x0 + bw - 2.3], [y0 + 1.4, y0 + bh - 1.4],
                            color=c_border, lw=0.75, zorder=3,
                        )
                    else:
                        ax.add_patch(mpatches.Rectangle((x0, y0), bw, bh, facecolor=base_col, edgecolor="none", zorder=2))
                    if (r == 4 and j == 4) or (r == 5 and j == 5):
                        _draw_dot(x0 + bw / 2.0, y0 + bh / 2.0)

                # Inner vertical separator lines
                if j > 0:
                    sep_col = c_border if col_idx == 1 and (r - j) >= 2 else c_muted
                    ax.plot([x0, x0], [y0, y0 + bh], color=sep_col, lw=0.45, zorder=3)

            # Crisp outer row frame
            ax.add_patch(
                mpatches.Rectangle(
                    (cx0, y0), (r + 1) * bw, bh,
                    facecolor="none", edgecolor=c_spine, linewidth=0.65, zorder=4,
                )
            )

    # Selective erasure backward arrows in Column 3 (r=4: j=4 -> j=1; r=5: j=5 -> j=3)
    cx3 = col_x0s[2]
    for r_arr, j_src, j_dst in [(4, 4, 1), (5, 5, 3)]:
        ym = row_y0s[r_arr] + bh / 2.0
        x_start = cx3 + j_src * bw + bw / 2.0 - 1.9
        x_end = cx3 + j_dst * bw + bw / 2.0 + 1.2
        ax.annotate(
            "", xy=(x_end, ym), xytext=(x_start, ym),
            arrowprops=dict(
                arrowstyle="-|>", color=c_erase_dark, lw=1.15,
                mutation_scale=6.8, shrinkA=0, shrinkB=0,
            ),
            zorder=6,
        )

    # Slanted "Sequence grows" guide along Column 1
    ax.annotate(
        "", xy=(77.2, 57.5), xytext=(39.2, 97.5),
        arrowprops=dict(arrowstyle="-|>", color=SCHEME_A["filler"], lw=0.85, mutation_scale=6.2),
    )
    ax.text(59.6, 80.2, "Sequence grows", fontsize=6.7, color=c_spine, rotation=-46.5, ha="center", va="center")

    # ==================== Downward Arrows & Terminal KV Row ====================
    kv_y = 24.1
    kv_h = 8.05
    kv_w = 7.72

    for col_idx, cx0 in enumerate(col_x0s):
        mid_x = cx0 + 3.5 * bw
        ax.annotate(
            "", xy=(mid_x, kv_y + kv_h + 1.4), xytext=(mid_x, row_y0s[-1] - 1.2),
            arrowprops=dict(arrowstyle="-|>", color=SCHEME_A["filler"], lw=0.9, mutation_scale=6.0, shrinkA=0, shrinkB=0),
        )

        for j in range(7):
            kx = cx0 + 0.52 + j * bw
            base_col = token_colors[j]
            if col_idx == 0:
                ax.add_patch(mpatches.Rectangle((kx, kv_y), kv_w, kv_h, facecolor=base_col, edgecolor=c_spine, linewidth=0.65))
            elif col_idx == 1:
                age = 6 - j
                if age >= 2:
                    fc = _blend_white(base_col, max(0.14, 0.72 ** age))
                    ax.add_patch(
                        mpatches.Rectangle(
                            (kx, kv_y), kv_w, kv_h,
                            facecolor=fc, edgecolor=c_border, linewidth=0.65, linestyle=(0, (2.0, 1.3)),
                        )
                    )
                else:
                    fc = _blend_white(base_col, 0.72 ** age)
                    ax.add_patch(mpatches.Rectangle((kx, kv_y), kv_w, kv_h, facecolor=fc, edgecolor=c_spine, linewidth=0.65))
            else:
                if j in (1, 3):
                    ax.add_patch(
                        mpatches.Rectangle(
                            (kx, kv_y), kv_w, kv_h,
                            facecolor="white", edgecolor=c_erase, linewidth=0.85, linestyle=(0, (2.2, 1.3)),
                        )
                    )
                    px, py = 1.9, 2.05
                    ax.plot([kx + px, kx + kv_w - px], [kv_y + py, kv_y + kv_h - py], color=c_erase, lw=0.95)
                    ax.plot([kx + px, kx + kv_w - px], [kv_y + kv_h - py, kv_y + py], color=c_erase, lw=0.95)
                else:
                    ax.add_patch(mpatches.Rectangle((kx, kv_y), kv_w, kv_h, facecolor=base_col, edgecolor=c_spine, linewidth=0.65))

    # ==================== Bottom 2-Line Column Summaries ====================
    footers = [
        ("Stale interference", "normal", c_spine, "100% KV", c_spine),
        ("Loses sys. prompt", "normal", c_muted, "Age window", c_muted),
        ("Exact 0-decay", "bold", c_ink, "Selective evict", c_spine),
    ]
    for cx0, (l1, w1, col1, l2, col2) in zip(col_x0s, footers):
        mx = cx0 + 3.5 * bw
        ax.text(mx, 14.8, l1, fontsize=7.4, fontweight=w1, color=col1, ha="center", va="center")
        ax.text(mx, 5.4, l2, fontsize=7.2, color=col2, ha="center", va="center")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    here = Path(__file__).resolve()
    paper_dir = (
        here.parents[4] / "paper"
        if len(here.parents) > 4 and (here.parents[4] / "paper" / "main.tex").is_file()
        else here.parents[2] / "build" / "paper"
    )
    default_out = paper_dir / "figures" / "fig1a_geometry.pdf"
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=default_out)
    build_fig1a_geometry(parser.parse_args().out)


if __name__ == "__main__":
    main()
