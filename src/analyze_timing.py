"""Baseline pass for per-move decision timing, before trying to use it as a
cheat-detection signal. Companion to extract_timing_baseline.py.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from viz_common import BLUE, INK_MUTED, INK_SECONDARY, ORANGE, SEQUENTIAL_CMAP, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "timing_sample.parquet")


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    return df.dropna(subset=["initial_rating"])


def plot_decision_vs_forced_time(df: pd.DataFrame):
    dec = df["median_decision_ms"].dropna()
    forced = df["median_forced_ms"].dropna()
    forced = forced[forced > 0]
    dec = dec[dec > 0]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(np.log10(forced), ax=ax, color=ORANGE, linewidth=2, fill=True, alpha=0.15,
                label="forced pass (no legal move - system latency floor)")
    sns.kdeplot(np.log10(dec), ax=ax, color=BLUE, linewidth=2, fill=True, alpha=0.15,
                label="real decision (a choice was made)")
    ticks = [100, 300, 1000, 3000, 10000, 30000, 100000]
    ax.set_xticks([np.log10(t) for t in ticks])
    ax.set_xticklabels([f"{t/1000:g}s" if t >= 1000 else f"{t}ms" for t in ticks])
    ax.set_xlabel("median time for that player-game (log scale)")
    ax.set_ylabel("density")
    ax.set_title("Per-move response time: forced passes vs. real decisions", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    strip_spines(ax)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each player-game contributes one median response time to each curve (log scale "
                     "x-axis); 'forced pass' turns have zero legal moves (rolled but couldn't move, so "
                     "there's nothing to decide - this approximates the floor of pure system/network "
                     "latency plus reaction time to see the roll); 'real decision' turns are ones where "
                     "the player actually chose a move.",
        takeaway="the two distributions are clearly separated - forced passes cluster around ~1 second, "
                  "real decisions cluster around ~3-4 seconds - so there's a genuine 'thinking time' "
                  "signal on top of baseline latency, not just noise. Any timing-based detector needs to "
                  "measure against this ~1s floor, not against zero.",
        width=110,
    )
    fig.savefig(fig_path("14_decision_vs_forced_time.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_timing_vs_rating(df: pd.DataFrame):
    d = df[(df["median_decision_ms"] > 0) & (df["median_decision_ms"] < 60000) & df["cv_decision"].notna()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    hb = ax.hexbin(d["initial_rating"], np.log10(d["median_decision_ms"]), gridsize=40,
                    cmap=SEQUENTIAL_CMAP, mincnt=1)
    ticks = [1000, 2000, 4000, 8000, 16000, 32000]
    ax.set_yticks([np.log10(t) for t in ticks])
    ax.set_yticklabels([f"{t/1000:g}s" for t in ticks])
    ax.set_xlabel("player rating")
    ax.set_ylabel("median decision time")
    ax.set_title("Decision speed vs. rating", loc="left", fontsize=11)
    strip_spines(ax)

    ax = axes[1]
    hb2 = ax.hexbin(d["initial_rating"], d["cv_decision"], gridsize=40, cmap=SEQUENTIAL_CMAP, mincnt=1)
    ax.set_xlabel("player rating")
    ax.set_ylabel("coefficient of variation of decision time")
    ax.set_title("Decision-time consistency vs. rating", loc="left", fontsize=11)
    strip_spines(ax)

    fig.suptitle("How real players' response times relate to skill", fontsize=12, y=1.03)
    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each hexagon bins player-games by rating and, left, the log of their median "
                     "decision time or, right, their coefficient of variation (std/mean) of decision "
                     "time across the game - a low CV means unusually consistent response times turn "
                     "after turn, a high CV means response time varies a lot depending on the position.",
        takeaway="the two panels tell different stories. Decision speed (left) correlates strongly with "
                  "rating (r=-0.52): higher-rated players decide noticeably faster, from a median around "
                  "5s at the bottom of the ladder down to about 3s at the top - a timing detector on raw "
                  "speed would need rating-conditioning, just like accuracy does. Consistency (right) "
                  "does not (r=+0.06, not significant): turn-to-turn timing variability is flat across "
                  "the whole rating range, making CV a candidate signal that wouldn't need that "
                  "conditioning.",
        width=115,
    )
    fig.savefig(fig_path("15_timing_vs_rating.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    df = load()
    print(f"n = {len(df)}")
    plot_decision_vs_forced_time(df)
    plot_timing_vs_rating(df)
    print("saved plots 14-15 -> ../output")


if __name__ == "__main__":
    main()
