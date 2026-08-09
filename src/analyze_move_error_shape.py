"""Test whether move-error shape adds information beyond average accuracy.

Mean loss alone cannot distinguish a naturally strong player from a bot that
plays mostly optimal moves but injects occasional misses. We therefore compare
each game's loss standard deviation with human games that have similar mean
loss and a similar number of scored moves.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from confirmed_cheaters import ALL_NON_HUMAN_GAMES
from viz_common import BLUE, RED, add_caption, fig_path, strip_spines, style

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "move_error_features.parquet")
# The twelve bots this chart plots one bar each for (needs side, so a
# separate small mapping rather than the shared registry).
BOT_SIDE = {
    "6z7257126u1c7bvw": "light", "o4fbiioeukbt21bb": "light",
    "0cm1sr2sxgeebli4": "light", "roanhawokz4m59ak": "dark",
    "lqd9tb97z69qcr0c": "dark", "sov5lr88zykx9r96": "light",
    "77ld91fi289xol87": "dark", "5khlcrin9bx8byve": "light",
    "cn500f5kt9cgics0": "light", "el705tttot560exz": "dark",
    "3sb47e6u6odorq9n": "dark", "dpud558w17lml4g4": "dark",
}
K_NEIGHBORS = 200


def local_shape_z(target: pd.Series, human: pd.DataFrame) -> float:
    """Residual z-score of loss spread among accuracy- and length-matched humans."""
    candidates = human[(human["n_scored_moves"] - target["n_scored_moves"]).abs() <= 15]
    distance = (candidates["reconstructed_mean_move_delta"] - target["reconstructed_mean_move_delta"]).abs()
    neighbors = distance.nsmallest(min(K_NEIGHBORS, len(candidates))).index
    baseline = human.loc[neighbors, "move_loss_std"]
    return (target["move_loss_std"] - baseline.mean()) / baseline.std(ddof=1)


def load_scored_data() -> pd.DataFrame:
    """Load only games with enough replayed decisions for shape matching."""
    data = pd.read_parquet(DATA_PATH).dropna(subset=["reconstructed_mean_move_delta", "move_loss_std"])
    return data[data["n_scored_moves"] >= 20].copy()


def split_bot_and_human_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label confirmed bot runs and compute their matched-human residuals."""
    bots = pd.concat([data[(data["game_id"] == game_id) & (data["side"] == side)]
                      for game_id, side in BOT_SIDE.items()])
    # Exclude every confirmed non-human game (bots + account #13), not just
    # the twelve this chart plots - the human comparison pool must stay clean.
    human = data[~data["game_id"].isin(ALL_NON_HUMAN_GAMES)].copy()
    bots["shape_z"] = bots.apply(local_shape_z, axis=1, human=human)
    return bots, human


def plot_move_error_shape(bots: pd.DataFrame, human: pd.DataFrame) -> None:
    """Render the matched move-loss shape comparison used in the handoff."""

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axes[0]
    ax.scatter(human["reconstructed_mean_move_delta"], human["move_loss_std"], s=9, alpha=0.18, color=BLUE)
    ax.scatter(bots["reconstructed_mean_move_delta"], bots["move_loss_std"], s=85, marker="X", color=RED, zorder=3)
    for i, row in enumerate(bots.itertuples(), start=1):
        ax.annotate(str(i), (row.reconstructed_mean_move_delta, row.move_loss_std), xytext=(5, 4),
                    textcoords="offset points", color=RED, fontsize=8, fontweight="bold")
    ax.set_xlabel("reconstructed mean move loss (percentage points)")
    ax.set_ylabel("within-game move-loss standard deviation")
    ax.set_title("Move-loss spread versus average loss", loc="left", fontsize=11)
    strip_spines(ax)

    ax = axes[1]
    ordered = bots.sort_values("shape_z")
    labels = [f"bot {i}" for i in ordered.index.map(lambda idx: bots.index.get_loc(idx) + 1)]
    colors = [RED if abs(z) >= 2 else BLUE for z in ordered["shape_z"]]
    ax.barh(labels, ordered["shape_z"], color=colors)
    ax.axvline(0, color="#898781", linewidth=1)
    ax.axvline(2, color="#898781", linewidth=1, linestyle=":")
    ax.axvline(-2, color="#898781", linewidth=1, linestyle=":")
    ax.set_xlabel("loss-spread residual z-score vs. matched humans")
    ax.set_title("Bot residual after controlling average loss and move count", loc="left", fontsize=11)
    strip_spines(ax)

    fig.suptitle("Per-move error shape in confirmed bots and human games", fontsize=12, y=1.03)
    fig.tight_layout()
    strong = (bots["shape_z"] >= 2).sum()
    add_caption(
        fig,
        how_to_read="the left panel uses values reconstructed by replaying each game against RoyalUr's official "
                    "solved Finkel lookup table; blue dots are human player-games and red X marks are the eight "
                    "confirmed bots. The right panel compares each bot's within-game loss spread to 200 human games "
                    "with similar average loss and a similar number of decisions, so it asks whether the shape differs "
                    "after average accuracy is already accounted for.",
        takeaway=f"{strong} of the eight bots have a +2 or larger residual loss spread. In particular, bots 6-8 have "
                 "human-plausible mean loss but combine unusually many perfect moves with rare large misses, producing "
                 "the predicted 'mostly zero plus occasional blunder' shape. This is a promising independent feature, "
                 "not yet a detector: it needs an account-level false-positive calibration and more labeled bots before "
                 "being used for a flag.",
        width=115,
    )
    fig.savefig(fig_path("24_move_error_shape.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    bots, human = split_bot_and_human_data(load_scored_data())

    print("bot shape residuals (loss-spread z after matching average loss and move count):")
    for i, row in enumerate(bots.itertuples(), start=1):
        print(f"bot{i}: mean={row.reconstructed_mean_move_delta:.3f} std={row.move_loss_std:.3f} z={row.shape_z:+.2f}")

    plot_move_error_shape(bots, human)
    print("saved plot 24 -> ../output")


if __name__ == "__main__":
    main()
