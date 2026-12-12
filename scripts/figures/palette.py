"""Unified Scheme A (Academic Cobalt & Vermilion) color palette and Matplotlib default-font style lock."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SCHEME_A: dict[str, str] = {
    # Role 1: Ours / Delta-Softmax flagship family
    "ours": "#1B56A8",          # Flagship Cobalt Blue (Delta-Softmax / 2048MB / Update trigger)
    "ours_dark": "#133D7A",     # Deep Cobalt text/accent
    "ours_light": "#6E9BE0",    # Soft Cobalt (Unlimited uncapped erasure)
    "ours_bg": "#EEF4FC",       # Table oursrow & light box fill

    # Role 2: Persistent 0-Decay / Keep / Tight Constant Pool (640MB)
    "keep": "#0E8A72",          # Emerald Teal (Exact 0-decay / System prompt / 640MB 0.0 B/tok)
    "keep_dark": "#0A6453",     # Deep Emerald text
    "keep_bg": "#DCF4EE",       # Zero-decay band & Page Pool fill

    # Role 3: Selective Erasure / Outdated / Threshold Trigger
    "erase": "#D14933",         # Vermilion Red-Orange (Outdated / Evicted / kappa cap)
    "erase_dark": "#9E2F1D",    # Deep Vermilion arrow/text
    "erase_bg": "#FDEAE6",      # Active cap wedge & ReLU^2 box fill

    # Role 4: Competitors
    "comp": "#D97706",          # Amber Gold (Gated DeltaNet)
    "comp_dark": "#92400E",     # Deep Amber text (50% leak)
    "comp_arrow": "#B45309",    # Amber arrow
    "comp_bg": "#FEF3C7",       # 50% leak wedge fill
    "aux": "#7E4A9E",           # Muted Plum (Diff. Transformer)

    # Role 5: Full-Memory Reference Baselines & Neutral Canvas
    "base": "#334155",          # Charcoal Slate (Full Memory / Transformer++ / Raw ReLU)
    "spine": "#475569",         # Open axis spines & block borders
    "muted": "#64748B",         # Secondary annotations & time arrows
    "filler": "#8E9EB0",        # Neutral sequence filler blocks
    "grid": "#E2E8F0",          # Subtle background grid
    "border_light": "#CBD5E1",  # Inset / legend light frame
    "ink": "#1E293B",           # Primary dark text
}


def apply_mpl_defaults(**overrides: object) -> None:
    """Reset Matplotlib strictly to its native default font (DejaVu Sans) and clean axis colors."""
    mpl.rcdefaults()
    params: dict[str, object] = {
        "axes.edgecolor": SCHEME_A["spine"],
        "xtick.color": SCHEME_A["ink"],
        "ytick.color": SCHEME_A["ink"],
        "text.color": SCHEME_A["ink"],
        "axes.labelcolor": SCHEME_A["ink"],
    }
    params.update(overrides)
    plt.rcParams.update(params)
