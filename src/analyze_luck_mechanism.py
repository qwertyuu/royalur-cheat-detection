"""Visualize what mean_roll_delta actually measures.

royalur.net/solved explains the site fully solved the game with value
iteration: it has the exact win probability of every reachable position
under optimal play. That makes an *equity-based* luck metric natural to
compute - for each roll, compare the win probability it produced to the
win probability averaged over all possible rolls at that same decision
point - rather than a naive average of the dice's face value.

This script compares that hypothesis against a naive, position-independent
reconstruction (mean roll value - 2) pulled directly from full game move
records in verify_luck_mechanism.py, to show they are measuring different
things.
"""
import os

import pandas as pd
from scipy import stats

from viz_common import BLUE, INK_MUTED, RED, add_caption, fig_path, strip_spines, style
import matplotlib.pyplot as plt

GAMES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "games.parquet")
SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "luck_mechanism_sample.parquet")


def load() -> pd.DataFrame:
    sample = pd.read_parquet(SAMPLE_PATH)
    games = pd.read_parquet(GAMES_PATH)
    merged = sample.merge(games[["game_id", "side", "did_win"]], on=["game_id", "side"], how="left")
    return merged.dropna(subset=["api_mean_roll_delta", "raw_all", "did_win"])


def plot_naive_vs_api_luck(df: pd.DataFrame):
    win = df[df["did_win"] == True]
    loss = df[df["did_win"] == False]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(loss["raw_all"], loss["api_mean_roll_delta"], s=10, alpha=0.4, color=RED, label="loss")
    ax.scatter(win["raw_all"], win["api_mean_roll_delta"], s=10, alpha=0.4, color=BLUE, label="win")
    lims = [
        min(df["raw_all"].min(), df["api_mean_roll_delta"].min()),
        max(df["raw_all"].max(), df["api_mean_roll_delta"].max()),
    ]
    ax.plot(lims, lims, color=INK_MUTED, linewidth=1, linestyle="--")
    ax.axhline(0, color=INK_MUTED, linewidth=0.7)
    ax.axvline(0, color=INK_MUTED, linewidth=0.7)
    ax.set_xlabel("naive dice-value luck: mean(roll value) − 2, position-independent")
    ax.set_ylabel("API's mean_roll_delta")
    ax.set_title("API luck metric vs. a naive dice-average reconstruction, by outcome", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    strip_spines(ax)

    r_naive, _ = stats.pointbiserialr(df["did_win"].astype(int), df["raw_all"])
    r_api, _ = stats.pointbiserialr(df["did_win"].astype(int), df["api_mean_roll_delta"])
    r_match, _ = stats.pearsonr(df["raw_all"], df["api_mean_roll_delta"])
    ax.text(0.02, 0.98,
            f"corr(naive, api) = {r_match:.2f}\ncorr(win, naive) = {r_naive:+.2f}\ncorr(win, api) = {r_api:+.2f}",
            transform=ax.transAxes, fontsize=9, color=INK_MUTED, va="top")

    fig.tight_layout()
    add_caption(
        fig,
        how_to_read="each point is one player-game from a 600-game sample with full move records pulled "
                     "and independently recomputed; x is a naive average of that side's own dice values "
                     "(position-independent - just the raw pips), y is the API's own reported "
                     "mean_roll_delta for the same side/game; the dashed line marks where the two would "
                     "agree (y=x); blue points are wins, red are losses.",
        takeaway="the two metrics only weakly agree (r=0.40, far from the y=x line) and separate very "
                  "differently by outcome - the naive dice average barely distinguishes wins from losses "
                  "(r=0.11), while the API's metric tracks winning strongly (r=0.56). Confirmed directly "
                  "by the site's developer: per-move luck is (win% after your actual roll + best move) "
                  "minus (mean win% after best moves across all possible rolls), summed over the game - "
                  "an equity-swing metric from the site's solved win-probability table, not a raw dice "
                  "average, and one the developer has noted is inflated by high-variance endgame rolls.",
        width=110,
    )
    fig.savefig(fig_path("11_naive_vs_api_luck.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    df = load()
    print(f"n = {len(df)}")
    plot_naive_vs_api_luck(df)
    print("saved plot 11 -> ../output")


if __name__ == "__main__":
    main()
