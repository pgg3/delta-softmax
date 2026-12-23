"""Unified Mathematical Plates palette (Single-Hue Blue Family + Neutral Baselines) and Matplotlib style lock."""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

SCHEME_A: dict[str, str] = {
    # Role 1: Ours / Delta-Softmax single-hue Mathematical Blue ramp (aligned with webpage --accent #214F97)
    "ours": "#214F97",          # Primary Mathematical Blue (Delta-Softmax / 2048MB / Update trigger)
    "ours_dark": "#0F2A56",     # Deep Mathematical Navy (640MB tight constant pool / flagship text)
    "ours_mid": "#3C6CB0",      # Readable medium-blue label for Unlimited slope annotation
    "ours_light": "#78A2D4",    # Light Sky-Cobalt (Unlimited uncapped erasure)
    "ours_bg": "#EDF3FA",       # Table oursrow & light box fill

    # Role 2: Mechanism Diagrams ONLY — Persistent 0-Decay / Keep / System Prompt (aligned with --m-ok #2F6B50)
    "keep": "#2F6B50",          # Restrained Mineral Forest Green (Exact 0-decay / System prompt / \cmark)
    "keep_dark": "#1F4F39",     # Deep Mineral Green text
    "keep_bg": "#E6F2EC",       # Zero-decay band & Page Pool fill

    # Role 3: Selective Erasure / Outdated / Spherical Cap (aligned with cap-plate.js hot #BD4A16)
    "erase": "#BD4A16",         # Terracotta Vermilion (Outdated / Evicted / kappa cap / \xmark)
    "erase_dark": "#8E340B",    # Deep Terracotta arrow/text
    "erase_bg": "#FBEDE6",      # Active cap wedge & ReLU^2 box fill

    # Role 4: Restrained Low-Chroma Baselines & Competitors (never compete with Ours blue)
    "comp": "#967652",          # Warm Ochre-Taupe (Gated DeltaNet)
    "comp_dark": "#6E5234",     # Deep Ochre text (50% leak)
    "comp_arrow": "#846644",    # Ochre arrow
    "comp_bg": "#F5EFE6",       # Subtle warm parchment fill (50% leak wedge)
    "aux_a": "#5E7F79",         # Muted Sage-Slate (FoX baseline)
    "aux": "#82738F",           # Muted Dusty Mauve (Diff. Transformer baseline)

    # Role 5: Full-Memory Reference Baselines & Ink Hierarchy (aligned with --ink/--body/--muted/--rule)
    "base": "#525E6E",          # Charcoal Slate (Full Memory / Transformer++ / Raw ReLU)
    "spine": "#323D4C",         # Open axis spines & block borders (--body)
    "muted": "#596577",         # Secondary annotations & time arrows (--muted)
    "filler": "#8896A6",        # Neutral sequence filler blocks
    "grid": "#D7DCE0",          # Subtle background grid (--rule)
    "border_light": "#C6CFD9",  # Inset / legend light frame
    "ink": "#101925",           # Primary dark text (--ink)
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
