"""Visualize within-player vs. between-player spread in quantization_tightness.
Companion to extract_crossgame_consistency.py.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from viz_common import BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crossgame_consistency.parquet")
TIMING_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_sample.parquet")


def main():
    style()
    df = pd.read_parquet(DATA_PATH).dropna(subset=["quant_tightness"])
    pop = pd.read_parquet(TIMING_PATH).dropna(subset=["quant_tightness"])
    pop_mu, pop_sigma = pop["quant_tightness"].mean(), pop["quant_tightness"].std()

    order = df.groupby("username")["quant_tightness"].mean().sort_values().index.tolist()
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axvspan(pop_mu - pop_sigma, pop_mu + pop_sigma, color=BLUE, alpha=0.08, zorder=0)
    ax.axvline(pop_mu, color=BLUE, linewidth=1.2, linestyle="--", alpha=0.6,
               label=f"population mean ± 1σ (n=1077)")

    for i, username in enumerate(order):
        vals = df.loc[df["username"] == username, "quant_tightness"]
        y = np.full(len(vals), i) + rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(vals, y, s=22, alpha=0.55, color=BLUE)
        ax.scatter([vals.mean()], [i], s=90, color=RED, marker="|", zorder=5)
        ax.text(0.595, i, f"std={vals.std():.3f}", fontsize=8, color=INK_MUTED, va="center")

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlim(0.40, 0.63)
    ax.set_xlabel("quantization tightness (one dot = one game)")
    ax.set_title("Within-player spread vs. the population, five high-volume real players", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each row is one real player with 22-25 of their own ranked Finkel games sampled "
                     "(not the same games as the earlier 1,077-row population sample); dots are "
                     "individual games (jittered vertically only for readability), the red tick is that "
                     "player's own mean; the blue band is the population mean ± 1 standard deviation "
                     "from the full 1,077-game sample.",
        takeaway="each player's own game-to-game spread is about as wide as the population band itself - "
                  "within-player std averages 0.024, barely different from the population's 0.027. "
                  "Individual humans don't have a distinctly tighter personal 'signature' on this metric; "
                  "most of what looks like population variation is actually ordinary game-to-game noise "
                  "any one player already has. Practical implication: a per-account historical baseline "
                  "wouldn't meaningfully outperform the population-level test already in use for this "
                  "specific metric.",
        width=112,
    )
    fig.savefig(fig_path("20_crossgame_consistency.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved plot 20 -> ../output")


if __name__ == "__main__":
    main()
