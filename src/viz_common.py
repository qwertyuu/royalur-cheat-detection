"""Shared palette, style, and caption helpers for the analysis plots.

Chart titles stay purely descriptive (what's plotted). Interpretation goes
in a two-part caption baked into the image, below the plot:
  - "How to read" (muted) - the mechanics: what a mark/axis/color means.
  - "Takeaway" (ink) - the actual conclusion drawn from the chart.
"""
import os
import textwrap

import seaborn as sns

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")

# --- validated palette (references/palette.md) ---
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#e34948"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
DIVERGING_CMAP = sns.diverging_palette(220, 10, s=75, l=50, sep=10, as_cmap=True)  # blue<->red
SEQUENTIAL_CMAP = sns.light_palette(BLUE, as_cmap=True)

CATEGORICAL = [BLUE, ORANGE, AQUA, RED]


def style():
    sns.set_theme(style="white", rc={
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SECONDARY,
        "text.color": INK,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "grid.color": GRID,
        "font.family": "sans-serif",
    })


def strip_spines(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def fig_path(name: str) -> str:
    return os.path.join(OUT_DIR, name)


def add_caption(fig, how_to_read: str, takeaway: str, width: int = 100, fontsize: float = 8.5):
    """Add a two-part caption below the figure: mechanics, then conclusion."""
    read_wrapped = textwrap.fill(f"How to read — {how_to_read}", width=width)
    take_wrapped = textwrap.fill(f"Takeaway — {takeaway}", width=width)

    n_read_lines = read_wrapped.count("\n") + 1
    linespacing = 1.45
    line_height_in = fontsize * linespacing / 72.0  # points -> inches
    fig_height_in = fig.get_size_inches()[1]
    para_gap_in = 0.14

    top_y = -0.03
    fig.text(0.0, top_y, read_wrapped, transform=fig.transFigure, ha="left", va="top",
              fontsize=fontsize, color=INK_MUTED, linespacing=linespacing)

    take_y = top_y - (n_read_lines * line_height_in + para_gap_in) / fig_height_in
    fig.text(0.0, take_y, take_wrapped, transform=fig.transFigure, ha="left", va="top",
              fontsize=fontsize, color=INK_SECONDARY, linespacing=linespacing, fontweight="bold")
